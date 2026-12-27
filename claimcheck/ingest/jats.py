"""Parse PMC JATS XML into a flat article record.

PMC ships full text as NISO JATS. We keep only what a verifier needs: the
identifiers (so a citation can be checked), the title, the abstract, and the
body split by section, with tables, figures and references discarded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

from ..text import normalise

_DROP_TAGS = {
    "table-wrap",
    "fig",
    "graphic",
    "inline-graphic",
    "media",
    "supplementary-material",
    "ref-list",
    "back",
    "funding-group",
    "author-notes",
}
_LABEL = re.compile(r"^\s*(\d+(\.\d+)*)[.)]?\s*")


@dataclass
class Section:
    title: str
    text: str


@dataclass
class Article:
    pmcid: str
    pmid: str = ""
    doi: str = ""
    title: str = ""
    journal: str = ""
    year: str = ""
    abstract: str = ""
    sections: list[Section] = field(default_factory=list)
    license: str = ""

    @property
    def url(self) -> str:
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{self.pmcid}/" if self.pmcid else ""


def _text_of(el: ET.Element) -> str:
    """Flatten an element, skipping structural noise, keeping inline markup."""
    out: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1]
        if tag in _DROP_TAGS or tag == "xref":
            # xref text ("[12]") carries no meaning once the ref list is gone,
            # but the tail after it is still part of the sentence.
            if node.tail:
                out.append(node.tail)
            return
        if node.text:
            out.append(node.text)
        for child in list(node):
            walk(child)
        if node.tail:
            out.append(node.tail)

    walk(el)
    return normalise("".join(out))


def _first(root: ET.Element, *paths: str) -> str:
    for path in paths:
        el = root.find(path)
        if el is not None:
            t = _text_of(el)
            if t:
                return t
    return ""


def _abstract_text(abstract: ET.Element) -> str:
    """Headings and paragraphs sit next to each other with no space in the XML, so reading it
    straight through gives "...were reported.ConclusionsTreatment did not..." as one sentence."""
    out: list[str] = []
    for el in abstract.iter():
        tag = el.tag.split("}")[-1]
        text = _text_of(el) if tag in ("title", "p") else ""
        if not text:
            continue
        if tag == "title":
            text = "" if text.lower() == "abstract" else text.rstrip(":. ") + ":"
        elif text[-1] not in ".!?":
            text += "."
        out.append(text)
    return normalise(" ".join(out)) or _text_of(abstract)


def _article_id(root: ET.Element, kind: str) -> str:
    for el in root.iter():
        if el.tag.split("}")[-1] == "article-id" and el.get("pub-id-type") == kind:
            return (el.text or "").strip()
    return ""


def parse(xml: str | bytes) -> Article | None:
    """Parse one JATS document. Returns None if it is not a usable article."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None

    pmcid = _article_id(root, "pmc") or _article_id(root, "pmcid")
    if pmcid and not pmcid.upper().startswith("PMC"):
        pmcid = f"PMC{pmcid}"
    art = Article(
        pmcid=pmcid,
        pmid=_article_id(root, "pmid"),
        doi=_article_id(root, "doi"),
        title=_first(root, ".//article-title"),
        journal=_first(root, ".//journal-title"),
    )
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "year" and not art.year:
            art.year = (el.text or "").strip()
        if tag == "license":
            art.license = (
                el.get("{http://www.w3.org/1999/xlink}href") or el.get("license-type") or ""
            ).strip()

    abstract = root.find(".//abstract")
    if abstract is not None:
        art.abstract = _abstract_text(abstract)

    body = root.find(".//body")
    if body is not None:
        for sec in body.findall(".//sec"):
            title_el = sec.find("title")
            title = _LABEL.sub("", _text_of(title_el)) if title_el is not None else ""
            paras = [_text_of(p) for p in sec.findall("p")]
            text = normalise(" ".join(t for t in paras if t))
            if text:
                art.sections.append(Section(title=title or "body", text=text))
        if not art.sections:  # unsectioned body
            paras = [_text_of(p) for p in body.findall(".//p")]
            text = normalise(" ".join(t for t in paras if t))
            if text:
                art.sections.append(Section(title="body", text=text))

    if not art.title or not (art.abstract or art.sections):
        return None
    return art
