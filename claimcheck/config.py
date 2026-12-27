"""Central configuration. Everything that a reviewer might want to change lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass(frozen=True)
class ChunkConfig:
    """How a full-text article is cut into retrievable passages."""

    target_words: int = 180
    overlap_sentences: int = 1
    min_words: int = 25
    # Sections that rarely contain evidence for or against a claim.
    drop_sections: tuple[str, ...] = (
        "references",
        "acknowledgements",
        "acknowledgments",
        "competing interests",
        "author contributions",
        "funding",
        "supplementary material",
    )


@dataclass(frozen=True)
class RetrievalConfig:
    bm25_candidates: int = 100
    dense_candidates: int = 100
    rrf_k: int = 60  # reciprocal-rank-fusion damping
    final_candidates: int = 50  # passed to the reranker
    top_k_evidence: int = 5  # passed to the verifier
    svd_components: int = 192
    min_df: int = 1


@dataclass(frozen=True)
class VerifyConfig:
    backend: str = os.environ.get("CLAIMCHECK_BACKEND", "torch")  # rules | torch | llm
    entail_threshold: float = 0.55
    # A verdict needs this many independent passages agreeing before it is
    # reported as anything other than NOT_ENOUGH_EVIDENCE.
    min_supporting_passages: int = 1
    llm_model: str = os.environ.get("CLAIMCHECK_LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str = os.environ.get("CLAIMCHECK_LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_s: float = 30.0


@dataclass(frozen=True)
class Paths:
    root: Path = field(default_factory=lambda: Path(os.environ.get("CLAIMCHECK_HOME", "work")))

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def corpus(self) -> Path:
        return self.root / "corpus.parquet"

    @property
    def passages(self) -> Path:
        return self.root / "passages.parquet"

    @property
    def bm25_db(self) -> Path:
        return self.root / "bm25.sqlite"

    @property
    def dense_dir(self) -> Path:
        return self.root / "dense"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        for p in (self.root, self.raw, self.dense_dir, self.models, self.reports):
            p.mkdir(parents=True, exist_ok=True)


CHUNK = ChunkConfig()
RETRIEVAL = RetrievalConfig()
VERIFY = VerifyConfig()
PATHS = Paths()
SEED = _env_int("CLAIMCHECK_SEED", 20261224)
