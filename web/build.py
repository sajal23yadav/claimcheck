"""Runs while the site is being built, so the first visitor doesn't wait for the model."""

import os
from pathlib import Path

os.environ["CLAIMCHECK_MODEL_DIR"] = str(Path(__file__).parent / "model")

from claimcheck.verify.transformer import model_dir  # noqa: E402

print("model ready in", model_dir())
