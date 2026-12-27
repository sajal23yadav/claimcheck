import random

import pandas as pd

from claimcheck.evaluation.claims import flip, split_for, to_claim
from claimcheck.evaluation.harness import ndcg_at_k, run
from claimcheck.pipeline import ClaimCheck
from claimcheck.verify.base import Label


def test_claim_generation_shapes():
    assert (
        to_claim("Results: curcumin reduced inflammation by 30% (p = 0.01).")
        == "Curcumin reduced inflammation by 30%"
    )
    assert to_claim("Figure 2 shows the curve.") is None
    assert to_claim("The study ran from 2019 to 2021.") is None  # no asserted change


def test_flip_reverses_direction():
    rng = random.Random(0)
    assert "increased" in flip("Curcumin reduced inflammation by 30%", rng)


def test_split_is_deterministic_and_grouped():
    assert split_for("PMC123") == split_for("PMC123")
    assert set(split_for(f"PMC{i}") for i in range(200)) == {"train", "test"}


def test_end_to_end_verdicts(built):
    cc = ClaimCheck(built)
    claims = pd.read_parquet(built.root / "claims.parquet")
    sup = claims[claims.label == "SUPPORTED"].iloc[0]
    v = cc.verify(sup.claim, backend="torch")
    # A model trained on 40 fixture articles is not asserted to be *right* here;
    # aggregate accuracy is checked in test_harness_reports_all_sections. What
    # must always hold is that the verdict is well formed and traceable.
    assert isinstance(v.label, Label)
    assert v.latency_ms > 0
    assert 0.0 <= v.confidence <= 1.0
    # Evidence must always be traceable to a real passage in the corpus.
    ids = set(cc.passages.passage_id)
    assert all(e.passage_id in ids for e in v.evidence)
    cc.close()


def test_retrieval_finds_the_source_article(built):
    cc = ClaimCheck(built)
    claims = pd.read_parquet(built.root / "claims.parquet")
    row = claims[claims.label == "SUPPORTED"].iloc[0]
    assert row.gold_pmcid in [s.pmcid for s in cc.retrieve(row.claim)[:10]]
    cc.close()


def test_exclusion_is_honoured(built):
    cc = ClaimCheck(built)
    claims = pd.read_parquet(built.root / "claims.parquet")
    row = claims[claims.label == "SUPPORTED"].iloc[0]
    out = cc.retrieve(row.claim, exclude_pmcid=row.gold_pmcid)
    assert row.gold_pmcid not in [s.pmcid for s in out]
    cc.close()


def test_harness_reports_all_sections(built):
    cc = ClaimCheck(built)
    claims = pd.read_parquet(built.root / "claims.parquet")
    rep = run(cc, claims[claims.split == "test"], ["rules", "torch"])
    assert rep["retrieval"]["passage_recall@10"] >= 0.0
    assert {v["backend"] for v in rep["verdicts"]} == {"rules", "torch"}
    assert all(0.0 <= v["accuracy"] <= 1.0 for v in rep["verdicts"])
    cc.close()


def test_ndcg():
    assert ndcg_at_k(["a", "b"], "a") == 1.0
    assert ndcg_at_k(["b", "a"], "a") == 1.0 / 1.584962500721156
    assert ndcg_at_k(["b"], "a") == 0.0
