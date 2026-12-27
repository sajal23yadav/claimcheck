"""Fuse lexical and dense result lists with Reciprocal Rank Fusion.

RRF is used instead of score averaging because BM25 scores and cosine
similarities live on different, corpus-dependent scales; ranks do not. Each
list contributes 1/(k + rank), which bounds the influence of any single
retriever and needs no tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import RETRIEVAL


@dataclass
class Candidate:
    passage_id: str
    rrf: float
    bm25: float = 0.0
    bm25_rank: int = 0
    dense: float = 0.0
    dense_rank: int = 0


def fuse(
    bm25: list[tuple[str, float]],
    dense: list[tuple[str, float]],
    k: int = RETRIEVAL.rrf_k,
    limit: int = RETRIEVAL.final_candidates,
) -> list[Candidate]:
    cands: dict[str, Candidate] = {}
    for rank, (pid, score) in enumerate(bm25, 1):
        c = cands.setdefault(pid, Candidate(pid, 0.0))
        c.bm25, c.bm25_rank = score, rank
        c.rrf += 1.0 / (k + rank)
    for rank, (pid, score) in enumerate(dense, 1):
        c = cands.setdefault(pid, Candidate(pid, 0.0))
        c.dense, c.dense_rank = score, rank
        c.rrf += 1.0 / (k + rank)
    return sorted(cands.values(), key=lambda c: (-c.rrf, c.passage_id))[:limit]
