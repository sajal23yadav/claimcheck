import pandas as pd

from claimcheck.index.bm25 import Bm25Index
from claimcheck.index.dense import DenseIndex
from claimcheck.index.hybrid import fuse

ROWS = pd.DataFrame(
    [
        {"passage_id": "a", "title": "t", "text": "curcumin reduced systemic inflammation by 30%"},
        {
            "passage_id": "b",
            "title": "t",
            "text": "metformin increased insulin sensitivity in mice",
        },
        {"passage_id": "c", "title": "t", "text": "no effect of caffeine on sleep latency"},
    ]
)


def test_bm25_stems_and_ranks(tmp_path):
    ix = Bm25Index(tmp_path / "b.sqlite")
    ix.build(ROWS)
    assert ix.search("curcumin reduces inflammation", 3)[0][0] == "a"
    ix.close()


def test_bm25_is_injection_safe(tmp_path):
    ix = Bm25Index(tmp_path / "b.sqlite")
    ix.build(ROWS)
    assert ix.search('" OR x MATCH "', 3) == []  # no crash, no results
    ix.close()


def test_dense_index_roundtrip(tmp_path):
    ix = DenseIndex(tmp_path / "d")
    ix.build(ROWS, components=2)
    again = DenseIndex(tmp_path / "d").load()
    assert again.search("insulin", 1)[0][0] == ix.search("insulin", 1)[0][0]


def test_rrf_prefers_agreement():
    both = fuse([("x", 9.0), ("y", 8.0)], [("x", 0.9), ("z", 0.8)])
    assert both[0].passage_id == "x"  # ranked by both lists
    assert both[0].bm25_rank == 1 and both[0].dense_rank == 1
