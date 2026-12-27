import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claimcheck.config import Paths  # noqa: E402
from claimcheck.corpus import build  # noqa: E402
from claimcheck.index.bm25 import Bm25Index  # noqa: E402
from claimcheck.index.dense import DenseIndex  # noqa: E402
from claimcheck.ingest.fixtures import write  # noqa: E402


@pytest.fixture(scope="session")
def built(tmp_path_factory) -> Paths:
    """A fully built miniature instance: corpus, both indexes, both models."""
    root = tmp_path_factory.mktemp("cc")
    paths = Paths(root=root)
    paths.ensure()
    write(paths.raw, n=40)
    df = build(paths.raw, paths.passages, progress=False)
    bm = Bm25Index(paths.bm25_db)
    bm.build(df)
    bm.close()
    DenseIndex(paths.dense_dir).build(df)

    from claimcheck.evaluation.claims import make_claims
    from claimcheck.training import train_all

    claims = make_claims(df, n_per_label=12)
    claims.to_parquet(paths.root / "claims.parquet", index=False)
    train_all(paths, claims=claims, epochs_rerank=40, epochs_nli=60, verbose=False)
    return paths


@pytest.fixture(scope="session")
def passages(built) -> pd.DataFrame:
    return pd.read_parquet(built.passages)
