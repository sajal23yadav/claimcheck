"""HTTP API.

Three endpoints that matter: /verify (the product), /search (retrieval only,
for debugging a bad verdict) and /healthz. /metrics exposes Prometheus-format
counters so latency and backend errors are visible without a log search.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..config import PATHS, Paths
from ..pipeline import ClaimCheck

_INDEX_HTML = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=2000)
    backend: str | None = Field(default=None, pattern="^(rules|torch|llm)$")
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    k: int = Field(default=10, ge=1, le=50)


def create_app(paths: Paths = PATHS) -> FastAPI:
    app = FastAPI(
        title="ClaimCheck",
        version="0.1.0",
        description="Evidence-grounded scientific claim verification over PMC.",
    )
    state: dict = {"cc": None, "started": time.time()}
    counters: dict[str, float] = defaultdict(float)

    def engine() -> ClaimCheck:
        if state["cc"] is None:
            if not Path(paths.passages).exists():
                raise HTTPException(503, f"no corpus at {paths.passages}; run build first")
            state["cc"] = ClaimCheck(paths)
        return state["cc"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/healthz")
    def healthz() -> dict:
        ready = Path(paths.passages).exists()
        return {
            "ok": ready,
            "uptime_s": round(time.time() - state["started"], 1),
            "corpus": str(paths.passages),
            "ready": ready,
        }

    @app.post("/verify")
    def verify(req: VerifyRequest) -> dict:
        cc = engine()
        t0 = time.perf_counter()
        try:
            v = cc.verify(req.claim, backend=req.backend, top_k=req.top_k)
        except RuntimeError as exc:
            counters["claimcheck_errors_total"] += 1
            raise HTTPException(400, str(exc)) from exc
        counters["claimcheck_requests_total"] += 1
        counters["claimcheck_latency_ms_sum"] += (time.perf_counter() - t0) * 1000
        counters[f"claimcheck_verdict_{v.label.value.lower()}_total"] += 1
        if not v.grounded:
            counters["claimcheck_ungrounded_total"] += 1
        return v.to_dict()

    @app.post("/search")
    def search(req: SearchRequest) -> dict:
        cc = engine()
        out = cc.retrieve(req.query)[: req.k]
        return {
            "query": req.query,
            "results": [
                {
                    "passage_id": s.passage_id,
                    "pmcid": s.pmcid,
                    "section": s.section,
                    "rerank_score": round(s.rerank_score, 4),
                    "retrieval_score": round(s.retrieval_score, 6),
                    "title": s.title,
                    "text": s.text[:600],
                }
                for s in out
            ],
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        lines = ["# Prometheus text format"]
        for k, v in sorted(counters.items()):
            lines.append(f"{k} {v}")
        return "\n".join(lines) + "\n"

    return app
