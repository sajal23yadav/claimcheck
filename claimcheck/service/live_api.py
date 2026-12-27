"""The public website: one page and one endpoint, both backed by live PubMed Central."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ..live import LiveClaimCheck, SourceUnavailable, topic_terms

_PAGE = (Path(__file__).parent / "live.html").read_text(encoding="utf-8")


class ClaimIn(BaseModel):
    claim: str = Field(min_length=8, max_length=300)


def create_live_app(engine: LiveClaimCheck | None = None) -> FastAPI:
    app = FastAPI(title="ClaimCheck", description="Checks claims against PubMed Central, live.")
    state = {"engine": engine}
    lock = threading.Lock()

    def get_engine() -> LiveClaimCheck:
        with lock:  # the model loads on the first request, once
            if state["engine"] is None:
                from ..verify.transformer import TransformerJudge

                state["engine"] = LiveClaimCheck(TransformerJudge())
        return state["engine"]

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return _PAGE

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "model_loaded": state["engine"] is not None}

    @app.post("/api/check")
    def check(body: ClaimIn, response: Response) -> dict:
        if len(topic_terms(body.claim)) < 2:
            raise HTTPException(
                422, "Write a full claim, such as “Vitamin C shortens the common cold”."
            )
        try:
            result = get_engine().check(body.claim)
        except SourceUnavailable as exc:
            raise HTTPException(503, "PubMed Central is not answering. Try again shortly.") from exc
        response.headers["Cache-Control"] = "no-store"
        return result.to_dict()

    return app
