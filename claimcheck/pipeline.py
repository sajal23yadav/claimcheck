"""End-to-end claim verification: retrieve -> rerank -> adjudicate.

The ordering is deliberate. Cheap lexical and dense retrieval cut millions of
passages to a hundred; a learned reranker orders those; only then does an
expensive adjudicator (a neural classifier or an LLM) look at anything. That
is the same shape as a production search stack, and it is why this runs on a
laptop rather than a GPU fleet.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS, RETRIEVAL, VERIFY, Paths, RetrievalConfig, VerifyConfig
from .index.bm25 import Bm25Index
from .index.dense import DenseIndex
from .index.hybrid import fuse
from .rerank.features import Doc, build_idf, featurise
from .rerank.model import Reranker
from .text import sentences, states_an_aim
from .verify import llm as llm_backend
from .verify import rules as rules_backend
from .verify import torch_nli
from .verify.base import Evidence, Label, Verdict

MAX_SENTENCE_CANDIDATES = 40


@dataclass
class Scored:
    passage_id: str
    text: str
    title: str
    pmcid: str
    section: str
    section_type: str
    retrieval_score: float
    rerank_score: float


class ClaimCheck:
    """Loads the indexes once and answers claims."""

    def __init__(
        self,
        paths: Paths = PATHS,
        retrieval: RetrievalConfig = RETRIEVAL,
        verify_cfg: VerifyConfig = VERIFY,
    ):
        self.paths, self.cfg, self.verify_cfg = paths, retrieval, verify_cfg
        self.passages: pd.DataFrame = pd.read_parquet(paths.passages)
        self._by_id = self.passages.set_index("passage_id")
        self.bm25 = Bm25Index(paths.bm25_db)
        self.dense = DenseIndex(paths.dense_dir).load()
        self.idf = build_idf(self.passages["text"].tolist())
        self.reranker = self._maybe(Reranker, paths.models / "reranker.pt")
        self.nli = self._maybe(torch_nli.NliNet, paths.models / "nli.pt")

    @staticmethod
    def _maybe(cls, path: Path):
        try:
            return cls.load(path) if path.exists() else None
        except Exception as exc:  # noqa: BLE001 - a bad checkpoint must not kill search
            print(f"warning: could not load {path.name}: {exc}")
            return None

    # ------------------------------------------------------------- retrieve
    def retrieve(self, claim: str, exclude_pmcid: str = "") -> list[Scored]:
        lex = self.bm25.search(claim, self.cfg.bm25_candidates)
        den = self.dense.search(claim, self.cfg.dense_candidates)
        cands = fuse(lex, den, k=self.cfg.rrf_k, limit=self.cfg.final_candidates)

        docs, keep = [], []
        for c in cands:
            if c.passage_id not in self._by_id.index:
                continue
            row = self._by_id.loc[c.passage_id]
            if exclude_pmcid and row.pmcid == exclude_pmcid:
                continue
            docs.append(
                Doc(
                    c.passage_id,
                    row.text,
                    row.title,
                    row.section_type,
                    c.bm25,
                    c.bm25_rank,
                    c.dense,
                    c.dense_rank,
                    c.rrf,
                )
            )
            keep.append((c, row))
        if not docs:
            return []

        if self.reranker is not None:
            feats = np.stack([featurise(claim, d, self.idf) for d in docs])
            scores = self.reranker.score(feats)
        else:
            scores = np.array([d.rrf for d in docs], dtype=np.float32)

        out = [
            Scored(
                c.passage_id,
                row.text,
                row.title,
                row.pmcid,
                row.section,
                row.section_type,
                c.rrf,
                float(s),
            )
            for (c, row), s in zip(keep, scores, strict=True)
        ]
        out.sort(key=lambda s: -s.rerank_score)
        return out

    # ------------------------------------------------------------ candidates
    def _sentence_candidates(self, top: list[Scored]) -> list[Evidence]:
        out: list[Evidence] = []
        for s in top:
            for sent in sentences(s.text):
                if len(sent.split()) < 4 or states_an_aim(sent):
                    continue
                out.append(
                    Evidence(
                        passage_id=s.passage_id,
                        pmcid=s.pmcid,
                        quote=sent,
                        stance="neutral",
                        score=s.rerank_score,
                        section=s.section,
                        title=s.title,
                        url=f"https://pmc.ncbi.nlm.nih.gov/articles/{s.pmcid}/",
                    )
                )
                if len(out) >= MAX_SENTENCE_CANDIDATES:
                    return out
        return out

    def _passage_candidates(self, top: list[Scored]) -> list[Evidence]:
        return [
            Evidence(
                passage_id=s.passage_id,
                pmcid=s.pmcid,
                quote=s.text,
                stance="neutral",
                score=s.rerank_score,
                section=s.section,
                title=s.title,
                url=f"https://pmc.ncbi.nlm.nih.gov/articles/{s.pmcid}/",
            )
            for s in top
        ]

    # --------------------------------------------------------------- verify
    def verify(
        self,
        claim: str,
        backend: str | None = None,
        *,
        exclude_pmcid: str = "",
        top_k: int | None = None,
    ) -> Verdict:
        backend = backend or self.verify_cfg.backend
        t0 = time.perf_counter()
        ranked = self.retrieve(claim, exclude_pmcid=exclude_pmcid)
        top = ranked[: (top_k or self.cfg.top_k_evidence)]
        if not top:
            v = Verdict(
                claim,
                Label.NOT_ENOUGH_EVIDENCE,
                0.0,
                [],
                backend=backend,
                notes="nothing retrieved",
            )
            v.latency_ms = (time.perf_counter() - t0) * 1000
            return v

        if backend == "llm":
            v = llm_backend.verify(claim, self._passage_candidates(top), self.verify_cfg)
        elif backend == "torch":
            if self.nli is None:
                raise RuntimeError("no NLI model at work/models/nli.pt - run `claimcheck train`")
            v = torch_nli.verify(
                claim,
                self._sentence_candidates(top),
                self.nli,
                threshold=self.verify_cfg.entail_threshold,
                min_support=self.verify_cfg.min_supporting_passages,
            )
        elif backend == "rules":
            v = rules_backend.verify(
                claim,
                self._sentence_candidates(top),
                min_support=self.verify_cfg.min_supporting_passages,
            )
        else:
            raise ValueError(f"unknown backend {backend!r} (rules | torch | llm)")

        v.latency_ms = (time.perf_counter() - t0) * 1000
        return v

    def close(self) -> None:
        self.bm25.close()
