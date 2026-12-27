"""Scoring. Retrieval quality, verdict quality, grounding and latency."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline import ClaimCheck
from ..verify.base import Label

LABELS = ("SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE")


def ndcg_at_k(ranked_ids: list[str], gold: str, k: int = 10) -> float:
    for i, pid in enumerate(ranked_ids[:k], 1):
        if pid == gold:
            return 1.0 / math.log2(i + 1)
    return 0.0


def retrieval_metrics(cc: ClaimCheck, claims: pd.DataFrame, k: int = 10) -> dict:
    rows = claims[(claims.label != "NOT_ENOUGH_EVIDENCE") & (claims.gold_passage_id != "")]
    hits_p, hits_a, rr, ndcg, lat = [], [], [], [], []
    for _, c in rows.iterrows():
        t0 = time.perf_counter()
        ranked = cc.retrieve(c.claim)
        lat.append((time.perf_counter() - t0) * 1000)
        ids = [s.passage_id for s in ranked]
        arts = [s.pmcid for s in ranked]
        hits_p.append(float(c.gold_passage_id in ids[:k]))
        hits_a.append(float(c.gold_pmcid in arts[:k]))
        rr.append(1.0 / (ids.index(c.gold_passage_id) + 1) if c.gold_passage_id in ids else 0.0)
        ndcg.append(ndcg_at_k(ids, c.gold_passage_id, k))
    if not hits_p:
        return {}
    return {
        f"passage_recall@{k}": float(np.mean(hits_p)),
        f"article_recall@{k}": float(np.mean(hits_a)),
        "mrr": float(np.mean(rr)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        "retrieval_latency_p50_ms": float(np.percentile(lat, 50)),
        "retrieval_latency_p95_ms": float(np.percentile(lat, 95)),
        "n": len(hits_p),
    }


def _prf(y_true: list[str], y_pred: list[str]) -> dict:
    out = {}
    f1s = []
    for lab in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == lab),
        }
        f1s.append(f1)
    out["macro_f1"] = round(float(np.mean(f1s)), 4)
    return out


def verdict_metrics(cc: ClaimCheck, claims: pd.DataFrame, backend: str) -> dict:
    y_true, y_pred, lat, grounded, cited = [], [], [], [], []
    for _, c in claims.iterrows():
        exclude = str(c.get("exclude_pmcid") or "")
        v = cc.verify(c.claim, backend=backend, exclude_pmcid=exclude)
        y_true.append(c.label)
        y_pred.append(v.label.value)
        lat.append(v.latency_ms)
        grounded.append(float(v.grounded))
        if v.label is not Label.NOT_ENOUGH_EVIDENCE:
            cited.append(float(bool(v.evidence)))
    acc = float(np.mean([t == p for t, p in zip(y_true, y_pred, strict=True)]))
    res = {
        "backend": backend,
        "accuracy": round(acc, 4),
        **_prf(y_true, y_pred),
        "grounding_rate": round(float(np.mean(grounded)), 4),
        "cited_rate": round(float(np.mean(cited)) if cited else 0.0, 4),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "n": len(y_true),
        "confusion": {
            f"{t}->{p}": n for (t, p), n in Counter(zip(y_true, y_pred, strict=True)).items()
        },
    }
    return res


def run(
    cc: ClaimCheck, claims: pd.DataFrame, backends: list[str], out_json: Path | None = None
) -> dict:
    report = {
        "corpus": {"passages": int(len(cc.passages)), "articles": int(cc.passages.pmcid.nunique())},
        "claims": {lab: int((claims.label == lab).sum()) for lab in LABELS},
        "retrieval": retrieval_metrics(cc, claims),
        "verdicts": [],
    }
    for b in backends:
        try:
            report["verdicts"].append(verdict_metrics(cc, claims, b))
        except Exception as exc:  # noqa: BLE001 - a missing API key must not kill the run
            report["verdicts"].append({"backend": b, "error": str(exc)[:200]})
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    return report


def format_report(report: dict) -> str:
    L = []
    c = report["corpus"]
    L.append(f"corpus: {c['articles']:,} articles / {c['passages']:,} passages")
    L.append("claims: " + ", ".join(f"{k}={v}" for k, v in report["claims"].items()))
    r = report.get("retrieval") or {}
    if r:
        L.append("")
        L.append("retrieval")
        L.append(
            f"  passage recall@10 {r['passage_recall@10']:.3f}   "
            f"article recall@10 {r['article_recall@10']:.3f}   "
            f"MRR {r['mrr']:.3f}   nDCG@10 {r['ndcg@10']:.3f}"
        )
        L.append(
            f"  latency p50 {r['retrieval_latency_p50_ms']:.1f} ms   "
            f"p95 {r['retrieval_latency_p95_ms']:.1f} ms"
        )
    L.append("")
    L.append(f"{'backend':<10}{'acc':>7}{'macroF1':>9}{'ground':>8}{'p50ms':>8}{'p95ms':>8}")
    for v in report["verdicts"]:
        if "error" in v:
            L.append(f"{v['backend']:<10}  skipped: {v['error'][:60]}")
            continue
        L.append(
            f"{v['backend']:<10}{v['accuracy']:>7.3f}{v['macro_f1']:>9.3f}"
            f"{v['grounding_rate']:>8.3f}{v['latency_p50_ms']:>8.1f}{v['latency_p95_ms']:>8.1f}"
        )
    for v in report["verdicts"]:
        if "error" in v:
            continue
        L.append("")
        L.append(f"per-class [{v['backend']}]")
        for lab in LABELS:
            m = v[lab]
            L.append(
                f"  {lab:<22} P {m['precision']:.3f}  R {m['recall']:.3f}  "
                f"F1 {m['f1']:.3f}  n={m['support']}"
            )
    return "\n".join(L)
