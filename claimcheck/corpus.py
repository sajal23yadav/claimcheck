"""Build the passage table from a directory of JATS XML files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .chunking import passages
from .ingest.jats import parse


def build(xml_dir: Path, out_parquet: Path, progress: bool = True) -> pd.DataFrame:
    files = sorted(Path(xml_dir).glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no .xml files in {xml_dir}")
    rows, skipped = [], 0
    for i, f in enumerate(files, 1):
        art = parse(f.read_bytes())
        if art is None:
            skipped += 1
            continue
        rows.extend(p.to_dict() for p in passages(art))
        if progress and i % 200 == 0:
            print(f"  parsed {i}/{len(files)} articles, {len(rows)} passages", flush=True)
    if not rows:
        raise ValueError(f"parsed 0 usable articles from {xml_dir} ({skipped} skipped)")
    df = pd.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    print(
        f"corpus: {df.pmcid.nunique():,} articles, {len(df):,} passages "
        f"({skipped} unusable) -> {out_parquet}"
    )
    return df


def load(parquet: Path) -> pd.DataFrame:
    return pd.read_parquet(parquet)
