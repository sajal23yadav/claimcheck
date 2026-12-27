"""Hand-built features for the (claim, passage) reranker.

Kept explicit rather than learned end-to-end for three reasons: it trains in
seconds on CPU, every feature can be explained, and when the
reranker makes a bad call you can see which signal caused it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..text import has_negation, hedge_score, numbers, tokens

SECTION_TYPES = ("abstract", "results", "discussion", "methods", "intro", "other")

FEATURE_NAMES = (
    "bm25",
    "bm25_rr",
    "dense",
    "dense_rr",
    "rrf",
    "claim_coverage",
    "idf_coverage",
    "jaccard",
    "title_overlap",
    "num_shared",
    "num_closest_reldiff",
    "has_numbers_both",
    "len_words",
    "negation_mismatch",
    "hedge",
    *(f"sec_{s}" for s in SECTION_TYPES),
)
N_FEATURES = len(FEATURE_NAMES)


@dataclass
class Doc:
    passage_id: str
    text: str
    title: str
    section_type: str
    bm25: float = 0.0
    bm25_rank: int = 0
    dense: float = 0.0
    dense_rank: int = 0
    rrf: float = 0.0


def build_idf(texts: list[str]) -> dict[str, float]:
    """Document frequency over the corpus, for weighting rare claim terms."""
    n = max(1, len(texts))
    df: dict[str, int] = {}
    for t in texts:
        for tok in set(tokens(t)):
            df[tok] = df.get(tok, 0) + 1
    return {tok: math.log((n + 1) / (c + 0.5)) for tok, c in df.items()}


def featurise(claim: str, doc: Doc, idf: dict[str, float] | None = None) -> np.ndarray:
    idf = idf or {}
    c_tok, p_tok = tokens(claim), tokens(doc.text)
    c_set, p_set = set(c_tok), set(p_tok)
    shared = c_set & p_set

    coverage = len(shared) / len(c_set) if c_set else 0.0
    # sorted, because float sums depend on order and set order changes between runs
    idf_total = sum(idf.get(t, 1.0) for t in sorted(c_set)) or 1.0
    idf_cov = sum(idf.get(t, 1.0) for t in sorted(shared)) / idf_total
    jacc = len(shared) / len(c_set | p_set) if (c_set | p_set) else 0.0
    t_set = set(tokens(doc.title))
    title_ov = len(c_set & t_set) / len(c_set) if c_set else 0.0

    c_nums, p_nums = numbers(claim), numbers(doc.text)
    shared_nums = len(set(c_nums) & set(p_nums))
    if c_nums and p_nums:
        reldiff = min(abs(a - b) / max(abs(a), abs(b), 1e-6) for a in c_nums for b in p_nums)
    else:
        reldiff = 1.0

    sec = [1.0 if doc.section_type == s else 0.0 for s in SECTION_TYPES]
    return np.array(
        [
            doc.bm25,
            1.0 / doc.bm25_rank if doc.bm25_rank else 0.0,
            doc.dense,
            1.0 / doc.dense_rank if doc.dense_rank else 0.0,
            doc.rrf * 100.0,
            coverage,
            idf_cov,
            jacc,
            title_ov,
            float(shared_nums),
            float(reldiff),
            float(bool(c_nums and p_nums)),
            math.log1p(len(p_tok)) / 6.0,
            float(has_negation(claim) != has_negation(doc.text)),
            hedge_score(doc.text) * 10.0,
            *sec,
        ],
        dtype=np.float32,
    )
