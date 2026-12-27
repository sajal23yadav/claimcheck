"""Turn articles into retrievable passages.

Passage design drives everything downstream. Three rules:
  1. Never split a sentence. A verdict must quote a whole sentence.
  2. Overlap by one sentence so a claim spanning a boundary is still findable.
  3. Keep the section label. "Results" sentences are evidence; "Introduction"
     sentences are usually someone else's claim being restated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import CHUNK, ChunkConfig
from .ingest.jats import Article
from .text import sentences

# Section labels mapped to a coarse type used as a reranker feature.
_SECTION_TYPES = {
    "abstract": "abstract",
    "results": "results",
    "result": "results",
    "findings": "results",
    "discussion": "discussion",
    "conclusion": "discussion",
    "conclusions": "discussion",
    "methods": "methods",
    "method": "methods",
    "materials and methods": "methods",
    "introduction": "intro",
    "background": "intro",
}


def section_type(title: str) -> str:
    t = (title or "").strip().lower()
    if t in _SECTION_TYPES:
        return _SECTION_TYPES[t]
    for key, val in _SECTION_TYPES.items():
        if key in t:
            return val
    return "other"


@dataclass
class Passage:
    passage_id: str
    pmcid: str
    title: str
    journal: str
    year: str
    section: str
    section_type: str
    text: str
    n_words: int
    sent_start: int  # index of the first sentence within the section

    def to_dict(self) -> dict:
        return asdict(self)


def _pack(sents: list[str], cfg: ChunkConfig) -> list[tuple[int, str]]:
    """Greedy pack sentences up to target_words, overlapping by N sentences."""
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(sents):
        words, j = 0, i
        while j < len(sents) and words < cfg.target_words:
            words += len(sents[j].split())
            j += 1
        chunk = " ".join(sents[i:j]).strip()
        if len(chunk.split()) >= cfg.min_words or not out:
            out.append((i, chunk))
        if j >= len(sents):
            break
        i = max(j - cfg.overlap_sentences, i + 1)
    return out


def passages(article: Article, cfg: ChunkConfig = CHUNK) -> list[Passage]:
    """All passages for one article, abstract first."""
    out: list[Passage] = []
    blocks: list[tuple[str, str]] = []
    if article.abstract:
        blocks.append(("Abstract", article.abstract))
    for sec in article.sections:
        if sec.title.strip().lower() in cfg.drop_sections:
            continue
        blocks.append((sec.title, sec.text))

    for sec_title, text in blocks:
        sents = sentences(text)
        if not sents:
            continue
        for start, chunk in _pack(sents, cfg):
            pid = f"{article.pmcid}:{len(out):04d}"
            out.append(
                Passage(
                    passage_id=pid,
                    pmcid=article.pmcid,
                    title=article.title,
                    journal=article.journal,
                    year=article.year,
                    section=sec_title,
                    section_type=section_type(sec_title),
                    text=chunk,
                    n_words=len(chunk.split()),
                    sent_start=start,
                )
            )
    return out
