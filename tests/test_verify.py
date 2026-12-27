import numpy as np

from claimcheck.verify.base import Evidence, Label, check_grounding
from claimcheck.verify.rules import sentence_stance
from claimcheck.verify.rules import verify as rules_verify
from claimcheck.verify.torch_nli import CLASSES, NliNet, featurise


def ev(quote: str) -> Evidence:
    return Evidence("p1", "PMC1", quote, "neutral", 0.0, section="Results")


def test_rule_stances():
    claim = "curcumin reduces inflammation"
    assert sentence_stance(claim, "curcumin reduced inflammation by 30%")[0] == "support"
    assert sentence_stance(claim, "curcumin increased inflammation in the cohort")[0] == "refute"
    assert sentence_stance(claim, "no effect of curcumin on inflammation")[0] == "refute"
    assert sentence_stance(claim, "metformin improved insulin sensitivity")[0] == "neutral"


def test_rules_verdict_labels():
    claim = "curcumin reduces inflammation"
    assert (
        rules_verify(claim, [ev("curcumin reduced inflammation by 30%")]).label is Label.SUPPORTED
    )
    assert rules_verify(claim, [ev("curcumin increased inflammation")]).label is Label.REFUTED
    assert rules_verify(claim, [ev("the sky is blue today")]).label is Label.NOT_ENOUGH_EVIDENCE


def test_grounding_drops_invented_quotes():
    source = {"p1": "Curcumin reduced inflammation by 30% in mice."}
    ok, kept = check_grounding(
        [
            Evidence("p1", "PMC1", "curcumin reduced inflammation by 30%", "support", 1.0),
            Evidence("p1", "PMC1", "curcumin cured all disease", "support", 1.0),
        ],
        source,
    )
    assert ok is False and len(kept) == 1


def test_grounding_is_case_and_punctuation_insensitive():
    ok, kept = check_grounding(
        [Evidence("p1", "PMC1", "CURCUMIN, reduced inflammation!", "support", 1.0)],
        {"p1": "Curcumin reduced inflammation by 30%."},
    )
    assert ok and len(kept) == 1


def test_nli_features_detect_conflict():
    f = featurise("curcumin reduces inflammation", "curcumin increased inflammation")
    assert f[5] == 1.0  # pol_conflict
    f2 = featurise("curcumin reduces inflammation", "curcumin reduced inflammation")
    assert f2[6] == 1.0  # pol_agree


def test_nli_net_learns_separable_classes():
    rng = np.random.default_rng(0)
    X = np.concatenate(
        [rng.normal(m, 0.3, size=(120, len(featurise("a b", "a b")))) for m in (-1.0, 0.0, 1.0)]
    ).astype("float32")
    y = np.repeat(np.arange(len(CLASSES)), 120)
    net = NliNet()
    out = net.fit(X, y, epochs=60, verbose=False)
    assert out["train_accuracy"] > 0.9
    assert net.predict_proba(X[:4]).shape == (4, 3)
