"""Score the published model on held-out pairs, including the strictest version of each test:
only pairs where neither the claim nor the sentence appears in a training file.

    python -m training.score_pairs --out results/real/pairs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from claimcheck.live import CLASSES
from claimcheck.text import tokens
from claimcheck.verify.transformer import TransformerJudge

from .data import Pair, healthver, scifact, scifact_raw


def key(text: str) -> str:
    return " ".join(tokens(text))


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    f1 = {}
    for k, name in enumerate(CLASSES):
        tp = int(((y == k) & (pred == k)).sum())
        f1[name] = round(2 * tp / max(int((y == k).sum() + (pred == k).sum()), 1), 4)
    return {
        "pairs": len(y),
        "accuracy": round(float((y == pred).mean()), 4),
        "macro_f1": round(float(np.mean(list(f1.values()))), 4),
        "f1": f1,
        "always_neutral_accuracy": round(float((y == 2).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("live-out/pairs.json"))
    args = ap.parse_args()
    raw = scifact_raw(Path("artifacts/cache"))
    train = healthver("train") + scifact(raw, "train")
    claims, sents = {key(c) for c, *_ in train}, {key(s) for _, s, _ in train}

    def unseen(pairs: list[Pair]) -> list[Pair]:
        return [p for p in pairs if key(p[0]) not in claims and key(p[1]) not in sents]

    judge = TransformerJudge(args.model)
    report = {}
    for name, pairs in (
        ("HealthVer test", healthver("test")),
        ("SciFact dev", scifact(raw, "dev")),
    ):
        for label, subset in ((name, pairs), (f"{name}, all text unseen", unseen(pairs))):
            y = np.array([p[2] for p in subset])
            pred = judge.predict_pairs([(c, s) for c, s, _ in subset], 32).argmax(1)
            report[label] = score(y, pred)
            print(f"{label:<34} {report[label]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
