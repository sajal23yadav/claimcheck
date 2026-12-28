"""Real, human-labelled (claim, evidence sentence) pairs. Nothing here is generated.

HealthVer (Sarrouti et al. 2021, CC BY 4.0)  health claims people searched for, each paired with
    sentences from papers and labelled by annotators. Split by claim, as published.
SciFact   (Wadden et al. 2020, claims CC BY-NC 2.0)  claims written by scientists from citations,
    with the exact sentences that support or contradict them.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from claimcheck.live import CLASSES, topic_terms
from claimcheck.text import polarity, states_an_aim, stem, tokens

HEALTHVER = "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_{}.csv"
SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
_HV = {"Supports": "support", "Refutes": "refute", "Neutral": "neutral"}
_SF = {"SUPPORT": "support", "CONTRADICT": "refute"}

Pair = tuple[str, str, int]  # claim, sentence, index into CLASSES


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def healthver(split: str) -> list[Pair]:
    rows = csv.DictReader(io.StringIO(_get(HEALTHVER.format(split)).decode("utf-8")))
    return [
        (r["claim"].strip(), r["evidence"].strip(), CLASSES.index(_HV[r["label"]]))
        for r in rows
        if r["claim"].strip() and r["evidence"].strip()
    ]


def scifact_raw(cache: Path) -> dict[str, list[dict]]:
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / "scifact.tar.gz"
    if not tar.exists():
        tar.write_bytes(_get(SCIFACT))
    out = {}
    with tarfile.open(tar) as t:
        for name in ("claims_train", "claims_dev", "corpus"):
            f = t.extractfile(f"data/{name}.jsonl")
            out[name] = [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line]
    return out


def scifact(raw: dict, split: str, seed: int = 0) -> list[Pair]:
    """Rationales are support or refute. Neutral pairs come from the abstracts a claim cites: the
    sentence sharing most words with the claim, which is the easiest one to mistake for evidence,
    plus one at random."""
    rng = random.Random(seed)
    corpus = {str(d["doc_id"]): d["abstract"] for d in raw["corpus"]}
    out: list[Pair] = []
    for c in raw[f"claims_{split}"]:
        words = set(tokens(c["claim"]))
        for doc in map(str, c["cited_doc_ids"]):
            abstract = corpus.get(doc, [])
            sets = c["evidence"].get(doc, [])
            used = set()
            for ev in sets:
                used |= set(ev["sentences"])
                text = " ".join(abstract[i].strip() for i in sorted(ev["sentences"]))
                out.append((c["claim"], text, CLASSES.index(_SF[ev["label"]])))
            if sets:
                continue  # its other sentences may still lean one way, so they are not safe neutrals
            rest = [i for i in range(len(abstract)) if i not in used]
            if rest:
                rest.sort(key=lambda i: -len(words & set(tokens(abstract[i]))))
                pick = {rest[0], rng.choice(rest)}
                out += [(c["claim"], abstract[i].strip(), 2) for i in sorted(pick)]
    return out


# ---------------------------------------------------------------- lessons from the first model
# It treated any on-topic sentence as proof ("Metformin is widely prescribed" supported "metformin
# lowers glucose"). HealthVer's annotators were lenient about such sentences, and a few popular
# claims appear dozens of times. The three functions below correct for that.

_NO_EFFECT = re.compile(
    r"\b(not|no|nor|without|ineffective|unaffected|unchanged|fail(s|ed)?|lack(s|ed)?|little)\b",
    re.I,
)
_FINDING = re.compile(
    r"\b(associat|correlat|effective|efficac|prevent|protect|benefi|caus|inhibit|block|linked|led to"
    r"|result(s|ed)? in|show(s|ed|n)?\b|demonstrat|found|reveal|indicat|conclu|significan|surviv)",
    re.I,
)
_BACKGROUND = re.compile(
    r"\b(whether|widely|commonly|increasingly|frequently used|(has|have) been (used|studied|proposed"
    r"|suggested|tested|investigated)|(is|are) (used|prescribed|being|under|currently)|ongoing|remains?"
    r"|unknown|unclear|hypothes\w+|little is known|is an?|are among|were (recruited|enrolled|randomi[sz]ed"
    r"|assigned|measured|recorded|collected|obtained|included|asked|followed|analy[sz]ed|identified)"
    r"|we (measured|recorded|collected|enrolled|recruited|used|performed|searched|analy[sz]ed))\b",
    re.I,
)


def is_background(sentence: str) -> bool:
    """Says what was studied, used or measured, and reports no result."""
    if states_an_aim(sentence):
        return True
    return bool(
        _BACKGROUND.search(sentence)
        and not _FINDING.search(sentence)
        and not _NO_EFFECT.search(sentence)
        and polarity(sentence) == 0
    )


def cap_per_claim(pairs: list[Pair], n: int, seed: int = 0) -> list[Pair]:
    """At most n pairs per claim, so none is seen often enough to be answered from memory."""
    rng, groups = random.Random(seed), defaultdict(list)
    for p in pairs:
        groups[p[0]].append(p)
    out = []
    for rows in groups.values():
        rng.shuffle(rows)
        out += rows[:n]
    return out


def background_pairs(claims: list[str], sentences: list[str], per_claim: int = 2) -> list[Pair]:
    """Real sentences that share a claim's topic but report no result. All neutral."""
    pool = sorted({s for s in sentences if 6 <= len(s.split()) <= 60 and is_background(s)})
    index, toks = defaultdict(set), []
    for i, s in enumerate(pool):
        toks.append({stem(t) for t in tokens(s)})
        for t in toks[i]:
            index[t].add(i)
    out: list[Pair] = []
    for claim in claims:
        want = {stem(t) for t in topic_terms(claim)}
        score: Counter = Counter()
        for t in want:
            hits = index.get(t, ())
            for i in hits:
                score[i] += math.log(1 + len(pool) / (1 + len(hits)))
        out += [(claim, pool[i], 2) for i, _ in score.most_common(per_claim)]
    return out


_SWAP = {
    "increases": "decreases", "increased": "decreased", "increase": "decrease", "reduces": "increases",
    "reduced": "increased", "reduce": "increase", "decreases": "increases", "decreased": "increased",
    "decrease": "increase", "lowers": "raises", "raises": "lowers", "lower": "higher", "higher": "lower",
    "improves": "worsens", "improve": "worsen", "worsens": "improves", "promotes": "suppresses",
    "inhibits": "activates", "induces": "suppresses", "activates": "inhibits", "suppresses": "promotes",
}  # fmt: skip


def mirrored(pairs: list[Pair]) -> list[Pair]:
    """The same sentence against the opposite claim. Only 'support' can be mirrored safely: evidence
    against 'X lowers Y' may have found no change, which does not support 'X raises Y'."""
    out = []
    for claim, sentence, y in pairs:
        words = claim.split()
        at = [i for i, w in enumerate(words) if w.lower().strip(".,") in _SWAP]
        if y == 0 and len(at) == 1 and not _NO_EFFECT.search(claim):
            w = words[at[0]].lower().strip(".,")
            words[at[0]] = words[at[0]].lower().replace(w, _SWAP[w])
            out.append((" ".join(words), sentence, 1))
    return out


def describe(name: str, pairs: list[Pair]) -> str:
    n = Counter(CLASSES[y] for *_, y in pairs)
    return f"{name:<16}{len(pairs):>6} pairs  {len({c for c, *_ in pairs}):>5} claims  {dict(n)}"


def main() -> None:
    """How independent are the tests? Print what they share with the training pairs."""
    raw = scifact_raw(Path("artifacts/cache"))
    train = healthver("train") + scifact(raw, "train")
    for name, test in (("HealthVer test", healthver("test")), ("SciFact dev", scifact(raw, "dev"))):
        print(describe(name, test))
        for what, i in (("claims", 0), ("sentences", 1)):
            seen = {" ".join(tokens(p[i])) for p in train}
            hit = sum(" ".join(tokens(p[i])) in seen for p in test)
            print(f"    pairs whose {what[:-1]} is also in a training file: {hit} of {len(test)}")


if __name__ == "__main__":
    main()
