"""Build a labelled claim set from the corpus itself.

There is no large public benchmark of (claim, PMC evidence) pairs that ships
with the data, so the harness manufactures one and is explicit about it:

* SUPPORTED - a finding sentence from a Results/Abstract section, lightly
  rewritten into a standalone claim.
* REFUTED   - the same claim with its direction flipped, or its effect size
  changed by a wide margin. The gold evidence is unchanged, so a system that
  retrieves well but reasons badly scores poorly here. This is the split that
  separates real entailment from keyword matching.
* NOT_ENOUGH_EVIDENCE - a claim from one article paired against a corpus from
  which its source article has been removed.

Known limitation, stated in the README as well: these claims are generated
from the same sentences the system retrieves, so absolute numbers run higher
than they would on an independent benchmark such as SciFact. They are valid
for comparing backends against each other, which is what they are used for.
"""

from __future__ import annotations

import hashlib
import random
import re

import pandas as pd

from ..config import SEED
from ..text import numbers, polarity, sentences, tokens

_FLIP = {
    "reduced": "increased",
    "reduces": "increases",
    "reduction": "increase",
    "decreased": "increased",
    "decreases": "increases",
    "decrease": "increase",
    "lowered": "raised",
    "lower": "higher",
    "declined": "rose",
    "increased": "reduced",
    "increases": "reduces",
    "increase": "reduction",
    "raised": "lowered",
    "higher": "lower",
    "rose": "declined",
    "improved": "worsened",
    "improves": "worsens",
    "improvement": "worsening",
    "worsened": "improved",
    "suppressed": "promoted",
    "promoted": "suppressed",
    "inhibited": "induced",
    "induced": "inhibited",
}
_LEAD = re.compile(
    r"^(however|moreover|furthermore|in addition|notably|"
    r"interestingly|overall|in contrast|finally|thus|therefore)[,\s]+",
    re.I,
)
_PAREN = re.compile(r"\s*\((?:[^()]*)\)")
_PVAL = re.compile(r"\s*,?\s*p\s*[<=>]\s*0?\.\d+", re.I)
_MARKER = re.compile(r"^(SYNTHETIC FIXTURE\.?\s*)", re.I)
_SECTION_LABEL = re.compile(
    r"^(background|objectives?|aims?|methods?|results?|findings|conclusions?|"
    r"interpretation|summary)\s*[:.\-]\s*",
    re.I,
)
# A claim needs an asserted change, not just a topic word like "decline".
_DIRECTION_VERBS = (
    "increas",
    "reduc",
    "decreas",
    "lower",
    "rais",
    "improv",
    "worsen",
    "suppress",
    "inhibit",
    "induc",
    "promot",
    "elevat",
    "attenuat",
    "enhanc",
    "declin",
    "diminish",
    "impair",
    "abolish",
)


def to_claim(sentence: str) -> str | None:
    """Turn a finding sentence into a standalone claim, or None if unsuitable."""
    s = _MARKER.sub("", sentence).strip()
    s = _SECTION_LABEL.sub("", s)
    s = _LEAD.sub("", s)
    s = _PAREN.sub("", s)
    s = _PVAL.sub("", s)
    s = re.sub(r"^(we|our|the present study|this study)\b[^,.]*[,]?\s*", "", s, flags=re.I)
    s = s.strip().rstrip(".")
    toks = tokens(s)
    if not (5 <= len(toks) <= 45):
        return None
    if polarity(s) == 0:
        return None
    if any(t in {"figure", "table", "supplementary"} for t in toks):
        return None
    # Require an asserted change: a direction verb, or a direction plus a number.
    has_verb = any(t.startswith(v) for t in toks for v in _DIRECTION_VERBS)
    if not has_verb and not numbers(s):
        return None
    return s[0].upper() + s[1:] if s else None


def flip(claim: str, rng: random.Random) -> str | None:
    """Produce a claim that the same evidence refutes."""
    words = claim.split()
    idxs = [i for i, w in enumerate(words) if re.sub(r"\W", "", w).lower() in _FLIP]
    if idxs:
        i = rng.choice(idxs)
        bare = re.sub(r"\W", "", words[i]).lower()
        words[i] = words[i].lower().replace(bare, _FLIP[bare])
        return " ".join(words)
    nums = numbers(claim)
    if nums:  # change the magnitude beyond any rounding
        n = rng.choice(nums)
        target = n * rng.choice([0.2, 0.25, 4.0, 5.0])
        fmt = f"{target:.0f}" if float(n).is_integer() else f"{target:.1f}"
        return re.sub(
            rf"(?<![\w.]){re.escape(str(int(n) if float(n).is_integer() else n))}",
            fmt,
            claim,
            count=1,
        )
    return None


def make_claims(
    passages: pd.DataFrame, n_per_label: int = 60, seed: int = SEED, test_frac: float = 0.3
) -> pd.DataFrame:
    """Return a DataFrame of claims with gold evidence ids."""
    rng = random.Random(seed)
    evidence_sections = passages[passages.section_type.isin(["results", "abstract"])]
    rows: list[dict] = []
    seen: set[str] = set()

    for _, p in evidence_sections.sample(frac=1.0, random_state=seed).iterrows():
        if len(rows) >= n_per_label * 2:
            break
        for sent in sentences(p.text):
            claim = to_claim(sent)
            if not claim or claim.lower() in seen:
                continue
            seen.add(claim.lower())
            n_sup = sum(1 for r in rows if r["label"] == "SUPPORTED")
            n_ref = sum(1 for r in rows if r["label"] == "REFUTED")
            if n_sup <= n_ref and n_sup < n_per_label:
                rows.append(
                    {
                        "claim": claim,
                        "label": "SUPPORTED",
                        "gold_pmcid": p.pmcid,
                        "gold_passage_id": p.passage_id,
                        "source_sentence": sent,
                    }
                )
            elif n_ref < n_per_label:
                flipped = flip(claim, rng)
                if flipped and flipped.lower() != claim.lower():
                    rows.append(
                        {
                            "claim": flipped,
                            "label": "REFUTED",
                            "gold_pmcid": p.pmcid,
                            "gold_passage_id": p.passage_id,
                            "source_sentence": sent,
                        }
                    )
            break  # one claim per passage keeps topics diverse

    # NOT_ENOUGH_EVIDENCE: claims whose source article is excluded at eval time.
    nei_pool = [r for r in rows if r["label"] == "SUPPORTED"]
    for r in rng.sample(nei_pool, min(n_per_label, len(nei_pool))):
        rows.append(
            {
                "claim": r["claim"],
                "label": "NOT_ENOUGH_EVIDENCE",
                "gold_pmcid": r["gold_pmcid"],
                "gold_passage_id": "",
                "source_sentence": r["source_sentence"],
                "exclude_pmcid": r["gold_pmcid"],
            }
        )

    df = pd.DataFrame(rows)
    if "exclude_pmcid" not in df.columns:
        df["exclude_pmcid"] = ""
    df = df.fillna({"exclude_pmcid": ""}).reset_index(drop=True)
    df["split"] = [split_for(pmcid, test_frac) for pmcid in df["gold_pmcid"]]
    return df


def split_for(pmcid: str, test_frac: float = 0.3) -> str:
    """Deterministic split *by article*.

    Grouping by article matters: claims from the same paper share vocabulary
    and the same gold passage, so a random row-level split would let the
    models memorise the test set. Hashing the PMCID keeps the assignment
    stable across runs and across machines.
    """
    h = int(hashlib.sha1(pmcid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"
