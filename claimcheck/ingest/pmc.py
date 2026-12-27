"""Fetch articles from the PMC Open Access Subset.

PMC publishes the OA Subset in a public, world-readable S3 bucket
(``pmc-oa-opendata``, us-east-1) with no credentials required. We talk to it
over plain HTTPS so there is no boto3 dependency and no AWS account.

Layout used here (``oa_comm`` = commercial-use-allowed licences):

    oa_comm/xml/all/PMC1234567.xml          one JATS document per article
    oa_comm/xml/metadata/csv/               filelist CSVs

If the bucket is unreachable (locked-down network, offline laptop) every entry
point raises :class:`SourceUnavailable` with the exact URL that failed, so the
caller can fall back to the bundled fixture corpus.
"""

from __future__ import annotations

import gzip
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

BUCKET = "pmc-oa-opendata"
REGION = "us-east-1"
BASE = f"https://{BUCKET}.s3.{REGION}.amazonaws.com"
PREFIXES = {"comm": "oa_comm/xml/all/", "noncomm": "oa_noncomm/xml/all/"}
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
USER_AGENT = "claimcheck/0.1 (+https://github.com/)"


class SourceUnavailable(RuntimeError):
    """The PMC bucket could not be reached. Message names the URL."""


@dataclass
class RemoteObject:
    key: str
    size: int

    @property
    def pmcid(self) -> str:
        return Path(self.key).stem


def _get(url: str, timeout: float = 60.0, retries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            return gzip.decompress(raw) if url.endswith(".gz") else raw
        except Exception as exc:  # noqa: BLE001 - re-raised below with context
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise SourceUnavailable(f"could not fetch {url}: {last}") from last


def list_objects(prefix: str = PREFIXES["comm"], limit: int = 200) -> list[RemoteObject]:
    """List up to ``limit`` article objects under ``prefix`` (paginated)."""
    out: list[RemoteObject] = []
    token = ""
    while len(out) < limit:
        q = {"list-type": "2", "prefix": prefix, "max-keys": str(min(1000, limit - len(out)))}
        if token:
            q["continuation-token"] = token
        url = f"{BASE}/?{urllib.parse.urlencode(q)}"
        root = ET.fromstring(_get(url))
        for c in root.findall(f"{_S3_NS}Contents"):
            key = c.findtext(f"{_S3_NS}Key") or ""
            if key.endswith(".xml"):
                out.append(RemoteObject(key, int(c.findtext(f"{_S3_NS}Size") or 0)))
        token = root.findtext(f"{_S3_NS}NextContinuationToken") or ""
        if (root.findtext(f"{_S3_NS}IsTruncated") or "false") != "true" or not token:
            break
    return out[:limit]


def fetch(key: str) -> bytes:
    return _get(f"{BASE}/{urllib.parse.quote(key)}")


def download(
    dest: Path, limit: int = 200, prefix: str = PREFIXES["comm"], progress: bool = True
) -> list[Path]:
    """Download ``limit`` JATS documents into ``dest``. Returns written paths."""
    dest.mkdir(parents=True, exist_ok=True)
    objects = list_objects(prefix=prefix, limit=limit)
    if not objects:
        raise SourceUnavailable(f"no objects under s3://{BUCKET}/{prefix}")
    written: list[Path] = []
    for i, obj in enumerate(objects, 1):
        target = dest / f"{obj.pmcid}.xml"
        if not target.exists():
            target.write_bytes(fetch(obj.key))
        written.append(target)
        if progress and i % 25 == 0:
            print(f"  downloaded {i}/{len(objects)}", flush=True)
    return written
