"""The live path, tested offline: a recorded-style NCBI answer and a stand-in judge."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from claimcheck.live import LiveClaimCheck, PubMedCentral, SourceUnavailable, queries, topic_terms
from claimcheck.verify.base import Label


def article(
    pmcid: str, result: str, kind: str = "research-article", title: str = "Zinc and glucose"
):
    return f"""<article article-type="{kind}"><front><journal-meta/><article-meta>
      <article-id pub-id-type="pmcid">{pmcid}</article-id>
      <title-group><article-title>{title}</article-title></title-group>
      <abstract><p>We tested whether zinc changes fasting glucose. {result}</p></abstract>
    </article-meta></front></article>"""


class FakePmc(PubMedCentral):
    def __init__(self, *articles: str, ids=None):
        super().__init__()
        self.xml = f"<pmc-articleset>{''.join(articles)}</pmc-articleset>"
        self.ids = [str(i) for i in range(len(articles))] if ids is None else ids
        self.asked: list[str] = []

    def _get(self, endpoint, **params):
        if endpoint == "esearch":
            self.asked.append(params["term"])
            ids = "".join(f"<Id>{i}</Id>" for i in self.ids)
            return ET.fromstring(f"<r><Count>{len(self.ids)}</Count><IdList>{ids}</IdList></r>")
        return ET.fromstring(self.xml)


class WordJudge:
    """'lowered' supports, 'raised' refutes, anything else is neutral."""

    name = "words"

    def predict(self, claim, sentences):
        table = {"lowered": [0.9, 0.05, 0.05], "raised": [0.05, 0.9, 0.05]}
        return np.array(
            [next((v for k, v in table.items() if k in s), [0.1, 0.1, 0.8]) for s in sentences]
        )


CLAIM = "Zinc lowers fasting glucose"
DOWN = "In our trial zinc clearly lowered fasting glucose."
UP = "In our trial zinc clearly raised fasting glucose."


def check(*articles, **kw):
    return LiveClaimCheck(WordJudge(), FakePmc(*articles, **kw)).check(CLAIM)


def test_direction_is_left_out_of_the_search():
    # Searching for "lowers" would hide the papers that found the opposite.
    assert topic_terms(CLAIM) == ["zinc", "fasting", "glucose"]
    assert "lowers" not in " ".join(queries(CLAIM))


def test_the_subject_survives_when_the_search_is_loosened():
    assert all("zinc" in q for q in queries("Zinc supplementation raises fasting blood glucose"))


def test_supported_with_a_quote_and_a_link():
    r = check(article("PMC1", DOWN))
    assert r.verdict.label is Label.SUPPORTED and r.verdict.grounded
    assert r.verdict.evidence[0].quote == DOWN
    assert r.verdict.evidence[0].url.endswith("/PMC1/")


def test_refuted():
    assert check(article("PMC1", UP)).verdict.label is Label.REFUTED


def test_disagreeing_papers_get_no_verdict_but_both_sides_are_shown():
    v = check(article("PMC1", UP), article("PMC2", DOWN)).verdict
    assert v.label is Label.NOT_ENOUGH_EVIDENCE and "disagree" in v.notes
    assert {e.stance for e in v.evidence} == {"support", "refute"}


def test_one_paper_repeating_itself_is_one_vote():
    loud = f"{UP} Again, zinc raised fasting glucose. Overall, zinc raised fasting glucose here."
    r = check(article("PMC1", loud), article("PMC2", DOWN), article("PMC3", DOWN))
    assert r.verdict.label is Label.SUPPORTED


def test_an_aim_is_not_evidence():
    v = check(article("PMC1", "")).verdict
    assert v.label is Label.NOT_ENOUGH_EVIDENCE and not v.evidence


@pytest.mark.parametrize(
    "bad",
    [article("PMC1", UP, kind="retraction"), article("PMC1", UP, title="RETRACTED: Zinc")],
)
def test_retracted_papers_are_ignored(bad):
    assert not check(bad).papers


def test_abstract_sections_are_not_glued_together():
    from claimcheck.ingest.jats import parse
    from claimcheck.text import sentences

    xml = article("PMC1", "").replace(
        "<abstract><p>We tested whether zinc changes fasting glucose. </p></abstract>",
        "<abstract><sec><title>Results</title><p>Harm was rare</p></sec>"
        "<sec><title>Conclusions</title><p>Zinc did nothing [<xref>1</xref>, <xref>2</xref>].</p></sec></abstract>",
    )
    assert sentences(parse(xml).abstract) == [
        "Results: Harm was rare.",
        "Conclusions: Zinc did nothing.",
    ]


def test_repaired_weights_cannot_overflow():
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as T
    from onnx import helper, numpy_helper

    from training.requantize import requantize

    w = np.array([[127, -127], [10, 0]], dtype=np.int8)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMulInteger", ["x", "w_quantized", "z", "w_zero_point"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", T.UINT8, [1, 2])],
            [helper.make_tensor_value_info("y", T.INT32, [1, 2])],
            [
                numpy_helper.from_array(w, "w_quantized"),
                numpy_helper.from_array(np.float32(0.5), "w_scale"),
                numpy_helper.from_array(np.int8(0), "w_zero_point"),
            ],
        )
    )
    before = w * 0.5
    assert requantize(model) == 1
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    assert 255 * int(np.abs(init["w_quantized"].astype(int)).max()) * 2 < 2**15
    assert np.abs(init["w_quantized"] * init["w_scale"] - before).max() <= 0.5
    assert requantize(model) == 0  # running it twice changes nothing
    assert onnx.__version__


def test_a_model_that_always_says_the_same_thing_refuses_to_start():
    from claimcheck.verify.transformer import TransformerJudge

    class Broken(TransformerJudge):
        def __init__(self):  # skip loading a real model
            self.self_test()

        def predict(self, claim, sentences, batch=8):
            return np.tile([0.2, 0.6, 0.2], (len(sentences), 1))

    with pytest.raises(RuntimeError, match="self-test"):
        Broken()


def test_nothing_found():
    v = check(ids=[]).verdict
    assert v.label is Label.NOT_ENOUGH_EVIDENCE and "No open-access paper" in v.notes


def test_an_outage_is_an_error_not_a_verdict(monkeypatch):
    def down(*_a, **_k):
        raise OSError("no route")

    monkeypatch.setattr("urllib.request.urlopen", down)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(SourceUnavailable):
        LiveClaimCheck(WordJudge()).check(CLAIM)


def test_website_api():
    from fastapi.testclient import TestClient

    from claimcheck.service.live_api import create_live_app

    app = create_live_app(LiveClaimCheck(WordJudge(), FakePmc(article("PMC1", DOWN))))
    with TestClient(app) as c:
        assert "ClaimCheck" in c.get("/").text
        body = c.post("/api/check", json={"claim": CLAIM}).json()
        assert body["label"] == "SUPPORTED" and body["papers"][0]["pmcid"] == "PMC1"
        assert c.post("/api/check", json={"claim": "hello there"}).status_code == 422
        assert c.post("/api/check", json={"claim": "x" * 301}).status_code == 422
