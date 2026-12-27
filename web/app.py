"""Vercel entry point for the live site."""

import os
from pathlib import Path

HERE = Path(__file__).parent
if (HERE / "model" / "model.int8.onnx").exists():  # put there by build.py
    os.environ.setdefault("CLAIMCHECK_MODEL_DIR", str(HERE / "model"))

from claimcheck.service.live_api import create_live_app  # noqa: E402

app = create_live_app()
