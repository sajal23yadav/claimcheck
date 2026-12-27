import pytest

from claimcheck.text import has_negation, numbers, polarity, sentences, states_an_aim, stem, tokens


def test_sentence_split_protects_abbreviations():
    s = "Treatment (e.g. at 5 mg) reduced pain vs. placebo. Fig. 2 shows this. Done."
    assert sentences(s) == [
        "Treatment (e.g. at 5 mg) reduced pain vs. placebo.",
        "Fig. 2 shows this.",
        "Done.",
    ]


def test_citation_markers_are_stripped():
    assert "[12" not in " ".join(sentences("Curcumin works [12,13]. Yes."))


def test_numbers_ignore_citation_markers():
    assert numbers("reduced by 42.5% [12,13]") == [42.5]


def test_polarity_handles_inflection_and_negation():
    assert polarity("curcumin reduces inflammation") == -1
    assert polarity("curcumin increased inflammation") == 1
    assert polarity("a 30% reduction in tumour volume") == -1
    assert polarity("did not increase risk") == -1  # negation flips
    assert polarity("the study was conducted in 2020") == 0


def test_negation_and_stem():
    assert has_negation("no effect was observed")
    assert not has_negation("an effect was observed")
    assert stem("reduces") == "reduc"
    assert tokens("ACE-inhibitors, 5mg") == ["ace-inhibitors", "5mg"]


@pytest.mark.parametrize(
    "sentence, aim",
    [
        ("We tested whether zinc changes glucose.", True),
        ("The aim of this trial was to compare two doses.", True),
        ("We investigated the effect of zinc on glucose.", True),
        ("Zinc reduced glucose by 12%.", False),
        ("Conclusion: zinc appears to reduce glucose.", False),
        ("Study participants on zinc had lower glucose.", False),
    ],
)
def test_aims_are_not_findings(sentence, aim):
    assert states_an_aim(sentence) is aim
