"""Check a claim against PubMed Central as it is right now. No local corpus, no download step.

    claim -> search PMC (NCBI E-utilities) -> read the full text of the best matches
          -> keep the sentences on topic -> judge each one -> weigh the papers

NCBI allows three requests a second without a key. A claim costs three to six, spaced out here.
"""

from __future__ import annotations

import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Protocol
from xml.etree import ElementTree as ET

import numpy as np

from .chunking import passages
from .ingest.jats import parse
from .text import DOWN_STEMS, HEDGES, NEGATIONS, UP_STEMS, is_background, sentences, stem, tokens
from .verify.base import Evidence, Label, Verdict, check_grounding

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MIN_INTERVAL_S = 0.36
CLASSES = ("support", "refute", "neutral")

# Words that say nothing about the topic. Direction words ("increases") are dropped from the search
# as well: a paper that found the opposite is exactly the paper that must not be filtered out.
_STOP = set(
    """a an and are as at be been being between both but by can cause caused causes causing compared
    do does during effect effects for from had has have if in into is it its lead leads less linked
    more most of on only or over patient patients people risk role show shows than that the their
    them then there these they this those to use used using was were when which while who will with
    associated association related result results significant significantly level levels""".split()
)
# Reviews weigh many studies together, so they are searched for first and count for more.
REVIEW = re.compile(r"systematic review|meta-?analys|cochrane|umbrella review", re.I)
_REVIEW_QUERY = '("systematic review"[Title] OR "meta-analysis"[Title] OR "Cochrane Database Syst Rev"[Journal])'
REVIEW_WEIGHT = 2.0
_NOTICE = {"retraction", "correction", "expression-of-concern", "addendum"}


class SourceUnavailable(RuntimeError):
    """PubMed Central could not be reached."""


class Judge(Protocol):
    name: str

    def predict(self, claim: str, sentences: list[str]) -> np.ndarray:
        """One row per sentence: P(support), P(refute), P(neutral)."""


def topic_terms(claim: str, limit: int = 8) -> list[str]:
    """The words worth searching for, in the order they were written."""
    out: list[str] = []
    for t in tokens(claim):
        t = t.strip("-'")
        if len(t) < 2 or t in _STOP or t in NEGATIONS or t in HEDGES or t.isdigit():
            continue
        if t.startswith(UP_STEMS + DOWN_STEMS):
            continue
        if t not in out:
            out.append(t)
    return out[:limit]


def queries(claim: str) -> list[str]:
    """Strict to loose. Later ones run only if the earlier ones found too few papers."""
    terms = topic_terms(claim)
    if not terms:
        return []
    near = [f"({t}[Title] OR {t}[Abstract])" for t in terms]
    out = [" AND ".join(near), " AND ".join(terms)]  # in the abstract, then anywhere in the paper
    if len(terms) > 2:
        # A claim usually opens with its subject, so that word stays while the rest become optional.
        out.append(f"{near[0]} AND ({' OR '.join(near[1:])})")
    return list(dict.fromkeys(out))


class PubMedCentral:
    """The two E-utilities calls we need, rate limited and retried."""

    def __init__(self, timeout: float = 25.0):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._last = 0.0

    def _get(self, endpoint: str, **params) -> ET.Element:
        url = f"{EUTILS}/{endpoint}.fcgi?{urllib.parse.urlencode({**params, 'tool': 'claimcheck'})}"
        last: Exception | None = None
        for attempt in range(4):
            with self._lock:
                wait = self._last + MIN_INTERVAL_S - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as r:
                    return ET.fromstring(r.read())
            except (OSError, ET.ParseError) as exc:  # URLError, HTTPError and timeouts are OSErrors
                last = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503):
                    break
                time.sleep(0.8 * (attempt + 1))
        raise SourceUnavailable(f"PubMed Central did not answer: {last}") from last

    def search(self, term: str, n: int) -> tuple[list[str], int]:
        root = self._get(
            "esearch",
            db="pmc",
            term=f"({term}) AND open access[filter]",
            retmax=n,
            sort="relevance",
        )
        return [e.text or "" for e in root.findall(".//IdList/Id")], int(
            root.findtext("Count") or 0
        )

    def articles(self, ids: list[str]) -> list:
        root = self._get("efetch", db="pmc", id=",".join(ids), retmode="xml")
        out = []
        for el in root.iter("article"):
            if (el.get("article-type") or "") in _NOTICE:
                continue
            art = parse(ET.tostring(el))
            if art and art.pmcid and not re.match(r"\W*(retracted|withdrawn)\b", art.title, re.I):
                out.append(art)
        return out


@dataclass
class LiveResult:
    verdict: Verdict
    found: int = 0
    papers: list[dict] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            **self.verdict.to_dict(),
            "found": self.found,
            "counts": {
                k: sum(e.stance == k for e in self.verdict.evidence) for k in ("support", "refute")
            },
            "papers": self.papers,
            "timings_ms": self.timings_ms,
        }


class LiveClaimCheck:
    def __init__(
        self,
        judge: Judge,
        source: PubMedCentral | None = None,
        *,
        max_papers: int = 12,
        max_sentences: int = 32,
        per_paper: int = 5,
        threshold: float = 0.7,  # stricter than the latest sweep suggests: silence beats a wrong answer
        margin: float = 0.25,
    ):
        self.judge = judge
        self.source = source or PubMedCentral()
        self.max_papers, self.max_sentences, self.per_paper = max_papers, max_sentences, per_paper
        self.threshold, self.margin = threshold, margin
        self._cache: OrderedDict[str, tuple[float, LiveResult]] = OrderedDict()

    # ---------------------------------------------------------------- find
    def _find(self, claim: str) -> tuple[list[str], int]:
        ids: list[str] = []
        found = 0
        for q in queries(claim)[:2]:
            got, _ = self.source.search(f"({q}) AND {_REVIEW_QUERY}", 20)
            if got:
                # Later reviews replace earlier ones. PMC numbers papers as they arrive, so the
                # highest numbers among the 20 most relevant are the newest.
                ids = sorted(got, key=int, reverse=True)[: self.max_papers // 2]
                break
        for q in queries(claim):
            got, count = self.source.search(q, self.max_papers)
            found = max(found, count)
            ids += [i for i in got if i not in ids]
            if len(ids) >= self.max_papers:
                break
        return ids[: self.max_papers], found

    def _on_topic(self, claim: str, arts: list) -> tuple[list[Evidence], dict[str, str]]:
        """Sentences that mention what the claim is about, best first."""
        pool, texts = [], {}
        for art in arts:
            for p in passages(art):
                if p.section_type == "methods":
                    continue
                # A paper's own finding is in its abstract and conclusions. Introductions and
                # discussions retell what other papers said, often ones that turned out wrong.
                own = p.section_type == "abstract" or "conclu" in p.section.lower()
                texts[p.passage_id] = p.text
                for s in sentences(p.text):
                    if 6 <= len(s.split()) <= 90 and not is_background(s):
                        pool.append((art, p, s, own, {stem(t) for t in tokens(s)}))
        terms = [stem(t) for t in topic_terms(claim)]
        want = set(terms)
        # What the claim is about comes first ("Antibiotics shorten the common cold"). A paper that
        # never names it, here or in its title, is about something else that also treats colds.
        subject = set(terms[:2])
        titles = {a.pmcid: {stem(t) for t in tokens(a.title)} for a in arts}
        df = Counter(t for *_, toks in pool for t in toks & want)
        idf = {t: math.log(1 + len(pool) / (1 + df[t])) for t in want}
        total = sum(idf.values()) or 1.0

        scored = []
        for art, p, s, own, toks in pool:
            cover = sum(idf[t] for t in toks & want) / total
            if cover >= 0.4 and subject & (toks | titles[art.pmcid]):
                scored.append((cover, art, p, s, own))
        if sum(r[-1] for r in scored) >= 3:
            scored = [r for r in scored if r[-1]]
        scored.sort(key=lambda r: -r[0])

        out, per, seen = [], Counter(), set()
        for score, art, p, s, _ in scored:
            key = (art.pmcid, s.lower())
            if per[art.pmcid] >= self.per_paper or key in seen:
                continue  # overlapping passages repeat sentences
            seen.add(key)
            per[art.pmcid] += 1
            out.append(
                Evidence(
                    p.passage_id, art.pmcid, s, "neutral", score, p.section, art.title, art.url
                )
            )
            if len(out) == self.max_sentences:
                break
        return out, texts

    # --------------------------------------------------------------- decide
    def _decide(self, claim: str, cands: list[Evidence], probs: np.ndarray) -> Verdict:
        """One vote per paper, weighted by its clearest sentence. A paper that repeats itself in
        the abstract, results and conclusion is still one paper."""
        best: dict[str, Evidence] = {}
        for ev, p in zip(cands, probs, strict=True):
            k = int(np.argmax(p))
            ev.stance, ev.score = CLASSES[k], float(p[k])
            if CLASSES[k] != "neutral" and ev.score >= self.threshold:
                if ev.pmcid not in best or ev.score > best[ev.pmcid].score:
                    best[ev.pmcid] = ev
        votes = sorted(best.values(), key=lambda e: -e.score)
        weight = {e.pmcid: REVIEW_WEIGHT if REVIEW.search(e.title) else 1.0 for e in votes}
        votes.sort(key=lambda e: (-weight[e.pmcid], -e.score))
        sup = sum(e.score * weight[e.pmcid] for e in votes if e.stance == "support")
        ref = sum(e.score * weight[e.pmcid] for e in votes if e.stance == "refute")
        name = self.judge.name
        if not votes:
            near = cands[:3]  # the most on-topic sentences; none was clear enough to take a side
            for ev in near:
                ev.stance = "neutral"
            return Verdict(claim, Label.NOT_ENOUGH_EVIDENCE, 0.0, near, backend=name)
        balance = (sup - ref) / (sup + ref)
        if abs(balance) < self.margin:
            note = "The papers disagree, so there is no clear answer."
            return Verdict(claim, Label.NOT_ENOUGH_EVIDENCE, 0.0, votes[:8], name, notes=note)
        label = Label.SUPPORTED if balance > 0 else Label.REFUTED
        win = "support" if balance > 0 else "refute"
        votes.sort(key=lambda e: (e.stance != win, -weight[e.pmcid], -e.score))
        confidence = votes[0].score * (1 + abs(balance)) / 2
        return Verdict(claim, label, confidence, votes[:8], backend=name)

    def check(self, claim: str) -> LiveResult:
        claim = " ".join(claim.split())
        hit = self._cache.get(claim.lower())
        if hit and time.time() - hit[0] < 3600:
            return hit[1]
        t0 = time.perf_counter()
        ids, found = self._find(claim)
        t1 = time.perf_counter()
        arts = self.source.articles(ids) if ids else []
        t2 = time.perf_counter()
        cands, texts = self._on_topic(claim, arts)
        t3 = time.perf_counter()
        if cands:
            probs = self.judge.predict(claim, [c.quote for c in cands])
            v = self._decide(claim, cands, probs)
            v.grounded, v.evidence = check_grounding(v.evidence, texts)
            if v.label is not Label.NOT_ENOUGH_EVIDENCE and not v.evidence:
                v.label, v.confidence = Label.NOT_ENOUGH_EVIDENCE, 0.0
        else:
            note = "No open-access paper on this topic was found." if not arts else ""
            v = Verdict(claim, Label.NOT_ENOUGH_EVIDENCE, 0.0, [], self.judge.name, notes=note)
        t4 = time.perf_counter()
        v.latency_ms = round((t4 - t0) * 1000, 1)
        res = LiveResult(
            v,
            found,
            [{"pmcid": a.pmcid, "title": a.title, "year": a.year, "url": a.url} for a in arts],
            {
                k: round(d * 1000, 1)
                for k, d in (
                    ("search", t1 - t0),
                    ("read", t2 - t1),
                    ("select", t3 - t2),
                    ("judge", t4 - t3),
                )
            },
        )
        self._cache[claim.lower()] = (time.time(), res)
        while len(self._cache) > 256:
            self._cache.popitem(last=False)
        return res
