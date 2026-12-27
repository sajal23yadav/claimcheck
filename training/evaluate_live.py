"""Score the whole system on live PubMed Central.

    python -m training.evaluate_live --model artifacts --out artifacts/live.json

SciFact's claims were written by scientists, and each is labelled as supported or contradicted by a
paper. We hide that paper's identity, let ClaimCheck search PubMed Central by itself, and count how
often it reaches the same verdict. PubMed Central changes daily, so reruns will differ slightly.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from claimcheck.live import LiveClaimCheck, SourceUnavailable
from claimcheck.verify.transformer import TransformerJudge

from .data import scifact_raw

WANT = {"SUPPORT": "SUPPORTED", "CONTRADICT": "REFUTED"}


def labelled(raw: dict, split: str) -> list[tuple[str, str]]:
    out = []
    for c in raw[f"claims_{split}"]:
        kinds = {ev["label"] for sets in c["evidence"].values() for ev in sets}
        if len(kinds) == 1:
            out.append((c["claim"], WANT[kinds.pop()]))
    return out


def summarise(rows: list[dict]) -> dict:
    said = [r for r in rows if r["got"] != "NOT_ENOUGH_EVIDENCE"]
    right = [r for r in said if r["got"] == r["want"]]
    out = {
        "claims": len(rows),
        "answered": len(said),
        "answer_rate": round(len(said) / max(len(rows), 1), 4),
        "correct_when_answered": round(len(right) / max(len(said), 1), 4),
        "correct_overall": round(len(right) / max(len(rows), 1), 4),
        "no_papers": sum(not r["papers"] for r in rows),
        "quotes_verified": round(float(np.mean([r["grounded"] for r in rows])), 4) if rows else 0,
        "latency_p50_s": round(float(np.median([r["seconds"] for r in rows])), 2) if rows else 0,
    }
    for lab in WANT.values():
        sub = [r for r in said if r["want"] == lab]
        out[f"correct_when_answered_{lab.lower()}"] = round(
            sum(r["got"] == lab for r in sub) / max(len(sub), 1), 4
        )
    return out


def run(cc: LiveClaimCheck, claims: list[tuple[str, str]], name: str) -> list[dict]:
    rows = []
    for i, (claim, want) in enumerate(claims, 1):
        t0 = time.perf_counter()
        try:
            r = cc.check(claim)
        except SourceUnavailable as exc:
            print(f"  skipped, {exc}", flush=True)
            continue
        v = r.verdict
        rows.append(
            {
                "claim": claim,
                "want": want,
                "got": v.label.value,
                "note": v.notes,
                "papers": len(r.papers),
                "found": r.found,
                "grounded": v.grounded,
                "seconds": round(time.perf_counter() - t0, 2),
                "evidence": [
                    {"pmcid": e.pmcid, "stance": e.stance, "score": round(e.score, 3)}
                    for e in v.evidence
                ],
            }
        )
        if i % 25 == 0:
            print(f"  {name} {i}/{len(claims)}  {summarise(rows)}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path("artifacts/cache"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/live.json"))
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--n", type=int, default=0, help="score only N claims")
    args = ap.parse_args()
    claims = labelled(scifact_raw(args.cache), args.split)
    if args.n:
        claims = random.Random(1).sample(claims, min(args.n, len(claims)))
    cc = LiveClaimCheck(TransformerJudge(args.model))
    rows = run(cc, claims, args.split)
    summary = {"split": args.split, "date": time.strftime("%Y-%m-%d"), **summarise(rows)}
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
