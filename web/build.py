"""Runs while the site is being built: fetches the package and the trained model from GitHub.

Doing it here means the first visitor doesn't wait for a 110 MB download.
"""

import io
import os
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = "https://codeload.github.com/sajal23yadav/claimcheck/tar.gz/refs/heads/main"

if not (HERE / "claimcheck").exists():
    with urllib.request.urlopen(SOURCE, timeout=60) as r:
        archive = tarfile.open(fileobj=io.BytesIO(r.read()))
    for member in archive.getmembers():
        member.name = member.name.partition("/")[2]  # drop the leading "claimcheck-main/"
        if member.name.startswith("claimcheck/"):
            archive.extract(member, HERE, filter="data")

os.environ["CLAIMCHECK_MODEL_DIR"] = str(HERE / "model")

from claimcheck.verify.transformer import model_dir  # noqa: E402

print("model ready in", model_dir())
