"""A small PyTorch reranker trained with a pairwise ranking loss.

Architecture: feature vector -> MLP -> scalar relevance. Training uses the
RankNet objective on (positive, negative) passage pairs for the same claim,
which optimises ordering directly rather than absolute scores.

Deliberately tiny: ~2k parameters, trains on CPU in seconds, and the
standardiser is stored with the weights so inference is reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import SEED
from .features import N_FEATURES


class Reranker(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sigma", torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sigma).squeeze(-1)

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        pos: np.ndarray,
        neg: np.ndarray,
        *,
        epochs: int = 120,
        lr: float = 3e-3,
        batch: int = 256,
        verbose: bool = True,
    ) -> dict:
        """pos/neg are aligned arrays of shape (n_pairs, n_features)."""
        # The layers were created before this seed, so draw their weights again: otherwise every
        # run starts from a different point and the published numbers cannot be reproduced.
        torch.manual_seed(SEED)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        allx = np.concatenate([pos, neg], axis=0)
        self.mu.copy_(torch.tensor(allx.mean(0), dtype=torch.float32))
        sd = allx.std(0)
        sd[sd < 1e-6] = 1.0
        self.sigma.copy_(torch.tensor(sd, dtype=torch.float32))

        P = torch.tensor(pos, dtype=torch.float32)
        N = torch.tensor(neg, dtype=torch.float32)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        n = len(P)
        history = []
        for epoch in range(epochs):
            perm = torch.randperm(n)
            total = 0.0
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                sp, sn = self(P[idx]), self(N[idx])
                # RankNet: P(pos ranked above neg) = sigmoid(sp - sn), target 1.
                loss = loss_fn(sp - sn, torch.ones_like(sp))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            history.append(total / max(n, 1))
            if verbose and (epoch + 1) % 40 == 0:
                with torch.no_grad():
                    acc = float((self(P) > self(N)).float().mean())
                print(f"  epoch {epoch + 1:3d}  loss {history[-1]:.4f}  pairwise acc {acc:.3f}")
        with torch.no_grad():
            self._pairwise_acc = float((self(P) > self(N)).float().mean())
        return {"loss": history, "pairwise_accuracy": self._pairwise_acc}

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def score(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros(0, dtype=np.float32)
        return self(torch.tensor(feats, dtype=torch.float32)).numpy()

    # -------------------------------------------------------------- storage
    def save(self, path: Path, meta: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        if meta:
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Reranker":
        m = cls()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        return m
