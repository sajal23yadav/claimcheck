from claimcheck.chunking import passages as chunk
from claimcheck.chunking import section_type
from claimcheck.ingest.jats import parse

XML = """<article><front><article-meta>
<article-id pub-id-type="pmc">777</article-id>
<title-group><article-title>T</article-title></title-group>
<abstract><p>Alpha beta gamma.</p></abstract></article-meta></front>
<body><sec><title>2. Results</title><p>Finding one here [4]. Finding two here.</p>
<table-wrap><p>table junk</p></table-wrap></sec>
<sec><title>References</title><p>ref junk</p></sec></body></article>"""


def test_parse_extracts_ids_and_drops_tables():
    art = parse(XML)
    assert art.pmcid == "PMC777"
    assert "table junk" not in art.sections[0].text
    assert art.sections[0].title == "Results"  # numeric label removed
    assert art.url.endswith("/PMC777/")


def test_parse_rejects_junk():
    assert parse("<not-xml") is None
    assert parse("<article><front/></article>") is None


def test_chunking_drops_reference_sections_and_keeps_types():
    art = parse(XML)
    ps = chunk(art)
    assert {p.section for p in ps} == {"Abstract", "Results"}
    assert {p.section_type for p in ps} == {"abstract", "results"}
    assert all(p.passage_id.startswith("PMC777:") for p in ps)


def test_section_type_mapping():
    assert section_type("Materials and Methods") == "methods"
    assert section_type("3.2 Discussion of results") == "results"
    assert section_type("Weird Heading") == "other"
