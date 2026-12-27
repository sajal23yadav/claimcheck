"""Dense (semantic) retrieval.

Two interchangeable encoders behind one interface:

* ``lsa``  (default) - TF-IDF over word and character n-grams, reduced with
  truncated SVD. No model download, trains in seconds, deterministic, and it
  closes most of the vocabulary-mismatch gap that pure BM25 leaves open.
* ``sbert`` - sentence-transformers, used automatically when the package and a
  local model are available. Better recall on paraphrase, needs a download.

Search is an exact inner product over L2-normalised vectors. At PMC-slice
scale (10^5-10^6 passages) a brute-force matmul in NumPy is both simpler and
faster than an ANN index; swap in hnswlib beyond that and the interface holds.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from ..config import RETRIEVAL, SEED


class DenseIndex:
    def __init__(self, directory: Path, encoder: str = "lsa"):
        self.dir = Path(directory)
        self.encoder = encoder
        self.model = None
        self.ids: list[str] = []
        self.vectors: np.ndarray | None = None
        self._sbert = None

    # ---------------------------------------------------------------- build
    def build(self, passages: pd.DataFrame, components: int = RETRIEVAL.svd_components) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        texts = (passages["title"].fillna("") + ". " + passages["text"].fillna("")).tolist()
        self.ids = passages["passage_id"].tolist()

        if self.encoder == "sbert":
            self.vectors = self._encode_sbert(texts)
        else:
            n_comp = max(2, min(components, len(texts) - 1, 2000))
            self.model = make_pipeline(
                TfidfVectorizer(
                    sublinear_tf=True,
                    min_df=RETRIEVAL.min_df,
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    lowercase=True,
                    max_features=400_000,
                ),
                TruncatedSVD(n_components=n_comp, random_state=SEED),
                Normalizer(copy=False),
            )
            self.vectors = self.model.fit_transform(texts).astype(np.float32)
            with open(self.dir / "lsa.pkl", "wb") as fh:
                pickle.dump(self.model, fh)

        np.save(self.dir / "vectors.npy", self.vectors)
        (self.dir / "ids.json").write_text(json.dumps(self.ids))
        (self.dir / "meta.json").write_text(
            json.dumps(
                {"encoder": self.encoder, "dim": int(self.vectors.shape[1]), "n": len(self.ids)}
            )
        )

    # ----------------------------------------------------------------- load
    def load(self) -> "DenseIndex":
        meta = json.loads((self.dir / "meta.json").read_text())
        self.encoder = meta["encoder"]
        self.ids = json.loads((self.dir / "ids.json").read_text())
        self.vectors = np.load(self.dir / "vectors.npy")
        if self.encoder == "lsa":
            with open(self.dir / "lsa.pkl", "rb") as fh:
                self.model = pickle.load(fh)
        return self

    # --------------------------------------------------------------- encode
    def _encode_sbert(self, texts: list[str]) -> np.ndarray:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        if self._sbert is None:
            self._sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        v = self._sbert.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(v, dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.encoder == "sbert":
            return self._encode_sbert(texts)
        if self.model is None:
            raise RuntimeError("dense index not built or loaded")
        return np.asarray(self.model.transform(texts), dtype=np.float32)

    # --------------------------------------------------------------- search
    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        if self.vectors is None:
            raise RuntimeError("dense index not built or loaded")
        q = self.encode([query])[0]
        sims = self.vectors @ q
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]
