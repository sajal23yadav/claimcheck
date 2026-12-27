"""LLM backend: ask a model to adjudicate, then refuse to trust it.

Design rules, in order of importance:

1. The model never sees the claim alone. It only sees retrieved passages, so
   it adjudicates rather than recalls. This is what stops a confident wrong
   answer from the model's parametric memory.
2. The model must return strict JSON with verbatim quotes. Anything it writes
   that is not a substring of the passage it cites is discarded by
   :func:`claimcheck.verify.base.check_grounding`.
3. If grounding strips the evidence, the verdict is downgraded to
   NOT_ENOUGH_EVIDENCE. A fluent paragraph with no checkable quote is worth
   nothing to a verifier.

Works against any OpenAI-compatible endpoint: OpenAI, Together, Groq, vLLM,
Ollama (``/v1``). Set CLAIMCHECK_LLM_BASE_URL and OPENAI_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import time

from ..config import VERIFY, VerifyConfig
from .base import Evidence, Label, Verdict, check_grounding

SYSTEM_PROMPT = """You are a careful scientific evidence adjudicator.

You will be given a CLAIM and numbered PASSAGES from peer-reviewed open-access
papers. Decide whether the passages support the claim, refute it, or do not
settle it.

Rules you must follow:
- Use ONLY the passages. Do not use anything you remember about the topic.
- Quote evidence verbatim. Every quote must be copied character-for-character
  from the passage you cite. Never paraphrase inside a quote.
- A passage that is about a different population, intervention or outcome is
  NOT evidence. Prefer NOT_ENOUGH_EVIDENCE over a stretch.
- A single study showing an effect supports the claim only as strongly as the
  study design allows; say so in your reasoning.

Return ONLY a JSON object of this exact shape:
{"label": "SUPPORTED" | "REFUTED" | "NOT_ENOUGH_EVIDENCE",
 "confidence": 0.0-1.0,
 "reasoning": "one or two sentences",
 "evidence": [{"passage": <int>, "quote": "<verbatim sentence>",
               "stance": "support" | "refute"}]}"""

_JSON = re.compile(r"\{.*\}", re.S)


class LLMUnavailable(RuntimeError):
    pass


def build_user_prompt(claim: str, candidates: list[Evidence]) -> str:
    blocks = [f"[{i}] ({ev.section}, {ev.pmcid}) {ev.quote}" for i, ev in enumerate(candidates, 1)]
    return f"CLAIM: {claim}\n\nPASSAGES:\n" + "\n\n".join(blocks)


def _call(messages: list[dict], cfg: VerifyConfig) -> str:
    import httpx  # noqa: PLC0415 - optional dependency, only needed for this backend

    key = os.environ.get(cfg.llm_api_key_env, "")
    if not key:
        raise LLMUnavailable(
            f"{cfg.llm_api_key_env} is not set; run with --backend rules or --backend torch"
        )
    r = httpx.post(
        f"{cfg.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": cfg.llm_model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        },
        timeout=cfg.llm_timeout_s,
    )
    if r.status_code >= 400:
        raise LLMUnavailable(f"{r.status_code} from {cfg.llm_base_url}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"]


def verify(claim: str, candidates: list[Evidence], cfg: VerifyConfig = VERIFY) -> Verdict:
    """Adjudicate with an LLM, then enforce grounding."""
    if not candidates:
        return Verdict(
            claim,
            Label.NOT_ENOUGH_EVIDENCE,
            0.0,
            [],
            backend="llm",
            notes="no candidate passages retrieved",
        )
    t0 = time.perf_counter()
    raw = _call(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(claim, candidates)},
        ],
        cfg,
    )
    claimed: list[Evidence] = []
    try:
        data = json.loads(_JSON.search(raw or "").group(0))
        label = Label(str(data["label"]).upper())
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
        for item in data.get("evidence", []):
            idx = int(item["passage"]) - 1
            if 0 <= idx < len(candidates):
                src = candidates[idx]
                claimed.append(
                    Evidence(
                        passage_id=src.passage_id,
                        pmcid=src.pmcid,
                        quote=str(item["quote"]),
                        stance=str(item.get("stance", "neutral")),
                        score=confidence,
                        section=src.section,
                        title=src.title,
                        url=src.url,
                    )
                )
    except (AttributeError, KeyError, TypeError, ValueError):
        # not JSON, or JSON of the wrong shape: treat it as no answer, never as a verdict
        return Verdict(
            claim,
            Label.NOT_ENOUGH_EVIDENCE,
            0.0,
            [],
            backend="llm",
            grounded=False,
            notes="model did not return the agreed JSON",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    grounded, kept = check_grounding(claimed, {c.passage_id: c.quote for c in candidates})
    notes = str(data.get("reasoning", ""))[:400]
    if not kept and label is not Label.NOT_ENOUGH_EVIDENCE:
        # The model asserted a verdict it could not evidence. Refuse it.
        label = Label.NOT_ENOUGH_EVIDENCE
        notes = f"downgraded: no quote survived grounding. model said: {notes}"
    return Verdict(
        claim,
        label,
        confidence,
        kept,
        backend="llm",
        latency_ms=(time.perf_counter() - t0) * 1000,
        grounded=grounded,
        notes=notes,
    )
