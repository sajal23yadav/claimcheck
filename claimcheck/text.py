"""Sentence splitting, normalisation and small text utilities.

Deliberately dependency-free: a reviewer can read every rule here, and the
behaviour does not change when a third-party tokeniser is upgraded.
"""

from __future__ import annotations

import re
import unicodedata

# Abbreviations that must not end a sentence.
_ABBREV = {
    "e.g",
    "i.e",
    "cf",
    "vs",
    "etc",
    "al",
    "fig",
    "figs",
    "eq",
    "ref",
    "refs",
    "approx",
    "ca",
    "dr",
    "prof",
    "mr",
    "mrs",
    "ms",
    "st",
    "no",
    "vol",
    "ed",
    "p",
    "pp",
    "sd",
    "se",
    "ci",
    "sem",
}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_WS = re.compile(r"\s+")
# "[12, 14-16]", and the "[,]" or "( ; )" left behind once the reference links are removed.
_CITATION = re.compile(r"\[\s*\d+(?:\s*[-,–]\s*\d+)*\s*\]|[\[(][\s,;–-]*[\])]")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-']*")

NEGATIONS = {
    "no",
    "not",
    "never",
    "neither",
    "nor",
    "none",
    "cannot",
    "without",
    "failed",
    "fails",
    "fail",
    "absent",
    "lacked",
    "lacks",
    "lack",
    "unable",
    "insufficient",
    "non",
    "unchanged",
    "unaffected",
    "ineffective",
}
# Direction words that flip meaning when swapped. Used by both the rule
# baseline and the synthetic-claim mutator.
ANTONYMS = {
    "increase": "decrease",
    "increased": "decreased",
    "increases": "decreases",
    "higher": "lower",
    "greater": "smaller",
    "elevated": "reduced",
    "improve": "worsen",
    "improved": "worsened",
    "improves": "worsens",
    "positive": "negative",
    "beneficial": "harmful",
    "protective": "harmful",
    "more": "less",
    "longer": "shorter",
    "faster": "slower",
    "upregulated": "downregulated",
    "induces": "inhibits",
    "promotes": "suppresses",
    "significant": "negligible",
    "effective": "ineffective",
}
ANTONYMS.update({v: k for k, v in list(ANTONYMS.items())})

HEDGES = {
    "may",
    "might",
    "could",
    "suggest",
    "suggests",
    "suggested",
    "appear",
    "appears",
    "possibly",
    "potentially",
    "likely",
    "unclear",
    "unknown",
    "hypothesis",
    "hypothesise",
    "hypothesize",
    "warrants",
    "preliminary",
}


def normalise(text: str) -> str:
    """NFKC-normalise, strip bracketed citation markers, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _CITATION.sub(" ", text)
    text = _WS.sub(" ", text)
    return re.sub(r" ([.,;])(?= |$)", r"\1", text).strip()  # "effect [12] ." -> "effect."


def sentences(text: str) -> list[str]:
    """Split into sentences, protecting common scientific abbreviations."""
    text = normalise(text)
    if not text:
        return []
    out: list[str] = []
    buf = ""
    for part in _SENT_END.split(text):
        buf = f"{buf} {part}".strip() if buf else part
        tail = buf.rstrip().rstrip("\")']")
        parts = tail.split()
        last = parts[-1].lower().strip("([{\"'").rstrip(".") if parts else ""
        if last in _ABBREV or re.fullmatch(r"[a-z]", last or " "):
            continue  # abbreviation: keep accumulating
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return [s for s in (s.strip() for s in out) if s]


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def numbers(text: str) -> list[float]:
    """Numeric literals, used to detect claims that disagree on magnitude."""
    out = []
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%?", normalise(text)):
        try:
            out.append(float(m.group(1)))
        except ValueError:
            pass
    return out


_AIM = re.compile(
    r"\b(test|investigat|examin|assess|evaluat|ask|explor|determin|stud(y|i))\w*\s+(whether|if|the effects?)\b"
    r"|^(\w+:\s*)?to (test|investigate|examine|assess|evaluate|explore|determine|compare|study)\b"
    r"|\b(aim(ed|s)?|sought|objective|purpose)\b[^.]*\bto\b",
    re.I,
)


def states_an_aim(sentence: str) -> bool:
    """'We tested whether X changes Y' asks a question. It is not a finding about X and Y,
    so it can never be evidence, however many words it shares with the claim."""
    return bool(_AIM.search(sentence))


def has_negation(text: str) -> bool:
    return bool(NEGATIONS & set(tokens(text)))


def hedge_score(text: str) -> float:
    t = tokens(text)
    return (len(HEDGES & set(t)) / len(t)) if t else 0.0


# --- direction / polarity -------------------------------------------------
# Antonym pairs break on inflection ("reduces" vs "increased"), so direction is
# detected from stems grouped by polarity instead.
_SUFFIXES = ("ingly", "edly", "ing", "ised", "ized", "ies", "ied", "ed", "es", "s")

UP_STEMS = (
    "increas",
    "higher",
    "highest",
    "greater",
    "elevat",
    "improv",
    "promot",
    "induc",
    "longer",
    "faster",
    "upregul",
    "risen",
    "rise",
    "gain",
    "enhanc",
    "boost",
    "augment",
    "amplif",
    "benefici",
    "protect",
    "rais",
    "accelerat",
    "potentiat",
)
DOWN_STEMS = (
    "reduc",
    "decreas",
    "lower",
    "lowest",
    "smaller",
    "diminish",
    "worsen",
    "suppress",
    "inhibit",
    "shorter",
    "slower",
    "downregul",
    "declin",
    "attenuat",
    "blunt",
    "impair",
    "harm",
    "ineffect",
    "abolish",
    "deplet",
    "delay",
    "fell",
    "loss",
)


def stem(token: str) -> str:
    """Crude suffix stripper. Enough to align 'reduces'/'reduced'/'reduction'."""
    t = token.lower()
    if t.endswith("tion") and len(t) > 6:
        t = t[:-4]
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def _count(toks: list[str], stems: tuple[str, ...]) -> int:
    """Prefix match: 'reduction', 'reduced' and 'reduces' all hit 'reduc'."""
    return sum(1 for t in toks for st in stems if t.startswith(st))


def polarity(text: str) -> int:
    """+1 if the text asserts an increase, -1 a decrease, 0 if unclear.

    Negation flips the sign: 'did not increase' reads as a decrease claim.
    """
    toks = tokens(text)
    up = _count(toks, UP_STEMS)
    down = _count(toks, DOWN_STEMS)
    sign = 0
    if up > down:
        sign = 1
    elif down > up:
        sign = -1
    return -sign if (sign and has_negation(text)) else sign


# ---------------------------------------------------------------- background or finding?
NO_EFFECT = re.compile(
    r"\b(not|no|nor|without|ineffective|unaffected|unchanged|fail(s|ed)?|lack(s|ed)?|little)\b",
    re.I,
)
_FINDING = re.compile(
    r"\b(associat|correlat|effective|efficac|prevent|protect|benefi|caus|inhibit|block|linked|led to"
    r"|result(s|ed)? in|show(s|ed|n)?\b|demonstrat|found|reveal|indicat|conclu|significan|surviv)",
    re.I,
)
_BACKGROUND = re.compile(
    r"\b(whether|widely|commonly|increasingly|frequently used|(has|have) been (used|studied|proposed"
    r"|suggested|tested|investigated)|(is|are) (used|prescribed|being|under|currently)|ongoing|remains?"
    r"|unknown|unclear|hypothes\w+|little is known|is an?|are among|were (recruited|enrolled|randomi[sz]ed"
    r"|assigned|measured|recorded|collected|obtained|included|asked|followed|analy[sz]ed|identified)"
    r"|we (measured|recorded|collected|enrolled|recruited|used|performed|searched|analy[sz]ed))\b",
    re.I,
)


_OPINION = re.compile(
    r"\b(believe[sd]?|belief|perceiv\w+|perception|worr(y|ied)|surveyed|respondents|misinformation"
    r"|likely to report)\b",
    re.I,
)


def is_background(sentence: str) -> bool:
    """Says what was studied, used or measured, and reports no result."""
    if states_an_aim(sentence) or _OPINION.search(sentence):
        return True
    return bool(
        _BACKGROUND.search(sentence)
        and not _FINDING.search(sentence)
        and not NO_EFFECT.search(sentence)
        and polarity(sentence) == 0
    )
