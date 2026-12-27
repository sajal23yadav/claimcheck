"""Verdict types and the grounding rule that every backend must satisfy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

from ..text import normalise


class Label(str, Enum):
    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    NOT_ENOUGH_EVIDENCE = "NOT_ENOUGH_EVIDENCE"


@dataclass
class Evidence:
    passage_id: str
    pmcid: str
    quote: str  # a sentence copied verbatim from the passage
    stance: str  # support | refute | neutral
    score: float
    section: str = ""
    title: str = ""
    url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    claim: str
    label: Label
    confidence: float
    evidence: list[Evidence] = field(default_factory=list)
    backend: str = ""
    latency_ms: float = 0.0
    grounded: bool = True
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.label.value
        return d


def _squash(s: str) -> str:
    return "".join(ch for ch in normalise(s).lower() if ch.isalnum() or ch == " ")


def check_grounding(
    evidence: list[Evidence], passages: dict[str, str]
) -> tuple[bool, list[Evidence]]:
    """Every quote must appear verbatim in the passage it cites.

    This is the guard against a fluent model inventing a supporting sentence.
    Unverifiable evidence is dropped, and the caller must downgrade a verdict
    that is left with nothing.
    """
    kept: list[Evidence] = []
    ok = True
    for ev in evidence:
        source = passages.get(ev.passage_id, "")
        if source and _squash(ev.quote) and _squash(ev.quote) in _squash(source):
            kept.append(ev)
        else:
            ok = False
    return ok, kept
