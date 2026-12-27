"""Transparent rule baseline.

No model. Decides stance from lexical overlap, negation parity and direction
words. It exists so every learned backend has a floor to beat, and so the
system still returns something when no model or API key is present.
"""

from __future__ import annotations

from ..text import has_negation, numbers, polarity, tokens
from .base import Evidence, Label, Verdict


def sentence_stance(claim: str, sentence: str) -> tuple[str, float]:
    c, s = set(tokens(claim)), set(tokens(sentence))
    if not c or not s:
        return "neutral", 0.0
    overlap = len(c & s) / len(c)
    if overlap < 0.25:
        return "neutral", overlap

    pc, ps = polarity(claim), polarity(sentence)
    direction_conflict = bool(pc and ps and pc != ps)
    # Negation only counts on its own when neither side states a direction;
    # otherwise polarity() has already folded it in.
    neg_mismatch = (not (pc and ps)) and (has_negation(claim) != has_negation(sentence))

    c_nums, s_nums = numbers(claim), numbers(sentence)
    num_conflict = False
    if c_nums and s_nums:
        closest = min(abs(a - b) / max(abs(a), abs(b), 1e-6) for a in c_nums for b in s_nums)
        num_conflict = closest > 0.5

    if direction_conflict or neg_mismatch or num_conflict:
        return "refute", min(1.0, overlap + 0.2)
    return "support", min(1.0, overlap + 0.1)


def verify(claim: str, candidates: list[Evidence], min_support: int = 1) -> Verdict:
    scored: list[Evidence] = []
    for ev in candidates:
        stance, conf = sentence_stance(claim, ev.quote)
        scored.append(Evidence(**{**ev.to_dict(), "stance": stance, "score": conf}))

    sup = [e for e in scored if e.stance == "support"]
    ref = [e for e in scored if e.stance == "refute"]
    if len(sup) >= min_support and len(sup) >= len(ref):
        best = sorted(sup, key=lambda e: -e.score)
        return Verdict(claim, Label.SUPPORTED, best[0].score, best[:5], backend="rules")
    if len(ref) >= min_support:
        best = sorted(ref, key=lambda e: -e.score)
        return Verdict(claim, Label.REFUTED, best[0].score, best[:5], backend="rules")
    return Verdict(
        claim,
        Label.NOT_ENOUGH_EVIDENCE,
        0.0,
        sorted(scored, key=lambda e: -e.score)[:5],
        backend="rules",
    )
