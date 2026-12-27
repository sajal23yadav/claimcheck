"""Score the whole system on live PubMed Central.

    python -m training.evaluate_live --model artifacts --out artifacts/live.json

SciFact's claims were written by scientists, and each is labelled as supported or contradicted by a
paper. We hide that paper's identity, let ClaimCheck search PubMed Central by itself, and count how
often it reaches the same verdict. PubMed Central changes daily, so reruns will differ slightly.
"""

from __future__ import annotations

import argparse
import copy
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


class Recorder(LiveClaimCheck):
    """Keeps every judged sentence, so cut-offs can be compared without searching again."""

    last: tuple = ()

    def _decide(self, claim, cands, probs):
        self.last = (claim, copy.deepcopy(cands), probs)
        return super()._decide(claim, cands, probs)


def sweep(cc: Recorder, claims: list[tuple[str, str]]) -> dict:
    """Pick the two cut-offs on SciFact's training claims, never on the ones we report."""
    kept = []
    for i, (claim, want) in enumerate(claims, 1):
        cc.last = ()
        try:
            cc.check(claim)
        except SourceUnavailable:
            continue
        kept.append((want, cc.last))
        if i % 25 == 0:
            print(f"  sweep {i}/{len(claims)}", flush=True)
    table = []
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        for margin in (0.0, 0.25, 0.5):
            cc.threshold, cc.margin = threshold, margin
            got = [
                (w, LiveClaimCheck._decide(cc, c[0], copy.deepcopy(c[1]), c[2]).label.value)
                for w, c in kept
                if c
            ]
            said = [(w, g) for w, g in got if g != "NOT_ENOUGH_EVIDENCE"]
            right = sum(w == g for w, g in said)
            row = {
                "threshold": threshold,
                "margin": margin,
                "answer_rate": round(len(said) / len(kept), 3),
                "correct_when_answered": round(right / max(len(said), 1), 3),
                # Right answers earn a point and wrong ones cost one. Silence costs nothing.
                "net": round((2 * right - len(said)) / len(kept), 3),
            }
            table.append(row)
            print("  " + "  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
    best = max(table, key=lambda t: t["net"])
    print(f"  best on the training claims: {best}", flush=True)
    return {"claims": len(kept), "best": best, "table": table}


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
    ap.add_argument("--sweep", action="store_true", help="compare cut-offs instead of scoring")
    args = ap.parse_args()
    claims = labelled(scifact_raw(args.cache), args.split)
    if args.n:
        claims = random.Random(1).sample(claims, min(args.n, len(claims)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        result = sweep(Recorder(TransformerJudge(args.model)), claims)
        args.out.write_text(json.dumps(result, indent=2))
        return
    cc = LiveClaimCheck(TransformerJudge(args.model))
    rows = run(cc, claims, args.split)
    summary = {"split": args.split, "date": time.strftime("%Y-%m-%d"), **summarise(rows)}
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
