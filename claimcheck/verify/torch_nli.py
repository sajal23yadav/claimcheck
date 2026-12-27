"""A small PyTorch entailment classifier over (claim, sentence) pairs.

Three classes: support / refute / neutral. The input is a short interpretable
feature vector rather than token embeddings, so the model trains on CPU in
seconds, needs no pretrained download, and its mistakes can be traced to a
feature. When a pretrained NLI model is available, this is the component to
swap; the interface is just ``predict(claim, sentences) -> (label, prob)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import SEED
from ..text import has_negation, hedge_score, numbers, polarity, tokens
from .base import Evidence, Label, Verdict

CLASSES = ("support", "refute", "neutral")
FEATURE_NAMES = (
    "coverage",
    "jaccard",
    "len_ratio",
    "pol_claim",
    "pol_sent",
    "pol_conflict",
    "pol_agree",
    "neg_claim",
    "neg_sent",
    "neg_mismatch",
    "num_both",
    "num_reldiff",
    "num_conflict",
    "hedge_sent",
    "shared_content",
)
N_FEATURES = len(FEATURE_NAMES)

_STOP = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "by",
    "to",
    "and",
    "or",
    "was",
    "were",
    "is",
    "are",
    "with",
    "for",
    "at",
    "from",
    "that",
    "this",
}


def featurise(claim: str, sentence: str) -> np.ndarray:
    c, s = tokens(claim), tokens(sentence)
    cs, ss = set(c), set(s)
    shared = cs & ss
    content = (cs - _STOP) & (ss - _STOP)
    coverage = len(shared) / len(cs) if cs else 0.0
    jacc = len(shared) / len(cs | ss) if (cs | ss) else 0.0
    len_ratio = (len(s) / len(c)) if c else 0.0

    pc, ps = polarity(claim), polarity(sentence)
    nc, ns = has_negation(claim), has_negation(sentence)
    cn, sn = numbers(claim), numbers(sentence)
    if cn and sn:
        reldiff = min(abs(a - b) / max(abs(a), abs(b), 1e-6) for a in cn for b in sn)
    else:
        reldiff = 1.0
    return np.array(
        [
            coverage,
            jacc,
            min(len_ratio, 5.0) / 5.0,
            float(pc),
            float(ps),
            float(bool(pc and ps and pc != ps)),
            float(bool(pc and ps and pc == ps)),
            float(nc),
            float(ns),
            float(nc != ns),
            float(bool(cn and sn)),
            float(reldiff),
            float(bool(cn and sn) and reldiff > 0.5),
            hedge_score(sentence) * 10.0,
            len(content) / max(len(cs - _STOP), 1),
        ],
        dtype=np.float32,
    )


class NliNet(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, len(CLASSES)),
        )
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sigma", torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sigma)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 200,
        lr: float = 5e-3,
        batch: int = 128,
        verbose: bool = True,
    ) -> dict:
        # The layers were created before this seed, so draw their weights again: otherwise every
        # run starts from a different point and the published numbers cannot be reproduced.
        torch.manual_seed(SEED)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        self.mu.copy_(torch.tensor(X.mean(0), dtype=torch.float32))
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0
        self.sigma.copy_(torch.tensor(sd, dtype=torch.float32))
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        # Class weights: neutral dominates because most retrieved sentences are
        # off-topic, and an unweighted model learns to answer "neutral" always.
        counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float32)
        weights = torch.tensor((counts.sum() / np.maximum(counts, 1)), dtype=torch.float32)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        hist = []
        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(len(Xt))
            tot = 0.0
            for i in range(0, len(Xt), batch):
                idx = perm[i : i + batch]
                loss = loss_fn(self(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
            hist.append(tot / len(Xt))
            if verbose and (epoch + 1) % 50 == 0:
                print(
                    f"  epoch {epoch + 1:3d}  loss {hist[-1]:.4f}  train acc {self.accuracy(X, y):.3f}"
                )
        return {"loss": hist, "train_accuracy": self.accuracy(X, y)}

    @torch.no_grad()
    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        self.eval()
        pred = self(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()
        return float((pred == y).mean())

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        if len(X) == 0:
            return np.zeros((0, len(CLASSES)), dtype=np.float32)
        return torch.softmax(self(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()

    def save(self, path: Path, meta: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        if meta:
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "NliNet":
        m = cls()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        return m


def verify(
    claim: str,
    candidates: list[Evidence],
    model: NliNet,
    threshold: float = 0.55,
    min_support: int = 1,
) -> Verdict:
    if not candidates:
        return Verdict(claim, Label.NOT_ENOUGH_EVIDENCE, 0.0, [], backend="torch")
    X = np.stack([featurise(claim, ev.quote) for ev in candidates])
    probs = model.predict_proba(X)
    scored: list[Evidence] = []
    for ev, p in zip(candidates, probs, strict=True):
        k = int(p.argmax())
        scored.append(Evidence(**{**ev.to_dict(), "stance": CLASSES[k], "score": float(p[k])}))

    sup = [e for e in scored if e.stance == "support" and e.score >= threshold]
    ref = [e for e in scored if e.stance == "refute" and e.score >= threshold]
    if len(ref) >= min_support and sum(e.score for e in ref) > sum(e.score for e in sup):
        best = sorted(ref, key=lambda e: -e.score)
        return Verdict(claim, Label.REFUTED, best[0].score, best[:5], backend="torch")
    if len(sup) >= min_support:
        best = sorted(sup, key=lambda e: -e.score)
        return Verdict(claim, Label.SUPPORTED, best[0].score, best[:5], backend="torch")
    return Verdict(
        claim,
        Label.NOT_ENOUGH_EVIDENCE,
        float(probs.max()) if len(probs) else 0.0,
        sorted(scored, key=lambda e: -e.score)[:5],
        backend="torch",
    )
