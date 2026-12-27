"""Build training sets and fit the two learned components.

Both training sets are derived from the corpus, so a user with a fresh PMC
slice can retrain without labelling anything by hand:

* Reranker - for each claim, the passage it was generated from is the positive;
  negatives are sampled from what retrieval actually returned for that claim.
  Training on retrieved negatives rather than random ones is what makes the
  reranker learn the decision it will face at inference.
* NLI      - the source sentence of a SUPPORTED claim is a support example; the
  same sentence against the flipped claim is a refute example; sentences from
  other articles are neutral.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .config import PATHS, RETRIEVAL, SEED, Paths
from .index.bm25 import Bm25Index
from .index.dense import DenseIndex
from .index.hybrid import fuse
from .rerank.features import Doc, build_idf, featurise
from .rerank.model import Reranker
from .text import sentences
from .verify.torch_nli import CLASSES, NliNet
from .verify.torch_nli import featurise as nli_featurise

NEGATIVES_PER_CLAIM = 4


def reranker_dataset(
    claims: pd.DataFrame,
    passages: pd.DataFrame,
    bm25: Bm25Index,
    dense: DenseIndex,
    idf: dict[str, float],
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    by_id = passages.set_index("passage_id")
    pos_rows, neg_rows = [], []

    for _, c in claims.iterrows():
        gold = str(c.get("gold_passage_id") or "")
        if not gold or gold not in by_id.index:
            continue
        lex = bm25.search(c.claim, RETRIEVAL.bm25_candidates)
        den = dense.search(c.claim, RETRIEVAL.dense_candidates)
        cands = {x.passage_id: x for x in fuse(lex, den, limit=RETRIEVAL.final_candidates)}

        g = cands.get(gold)
        grow = by_id.loc[gold]
        gold_doc = Doc(
            gold,
            grow.text,
            grow.title,
            grow.section_type,
            g.bm25 if g else 0.0,
            g.bm25_rank if g else 0,
            g.dense if g else 0.0,
            g.dense_rank if g else 0,
            g.rrf if g else 0.0,
        )
        gold_feat = featurise(c.claim, gold_doc, idf)

        pool = [pid for pid in cands if pid != gold and pid in by_id.index]
        if not pool:
            continue
        for pid in rng.sample(pool, min(NEGATIVES_PER_CLAIM, len(pool))):
            row, cand = by_id.loc[pid], cands[pid]
            doc = Doc(
                pid,
                row.text,
                row.title,
                row.section_type,
                cand.bm25,
                cand.bm25_rank,
                cand.dense,
                cand.dense_rank,
                cand.rrf,
            )
            pos_rows.append(gold_feat)
            neg_rows.append(featurise(c.claim, doc, idf))

    if not pos_rows:
        raise ValueError("no reranker training pairs; is the corpus indexed?")
    return np.stack(pos_rows), np.stack(neg_rows)


def nli_dataset(
    claims: pd.DataFrame, passages: pd.DataFrame, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    by_id = passages.set_index("passage_id")
    all_sents = [s for t in passages["text"].tolist() for s in sentences(t) if len(s.split()) >= 6]
    X, y = [], []
    idx = {c: i for i, c in enumerate(CLASSES)}

    for _, c in claims.iterrows():
        gold = str(c.get("gold_passage_id") or "")
        src = str(c.get("source_sentence") or "")
        if c.label == "SUPPORTED" and src:
            X.append(nli_featurise(c.claim, src))
            y.append(idx["support"])
        elif c.label == "REFUTED" and src:
            X.append(nli_featurise(c.claim, src))
            y.append(idx["refute"])
        # Neutrals: other sentences from the gold passage's article and random ones.
        if gold and gold in by_id.index:
            same = by_id.loc[gold]
            others = [s for s in sentences(same.text) if s != src]
            for s in rng.sample(others, min(2, len(others))):
                X.append(nli_featurise(c.claim, s))
                y.append(idx["neutral"])
        for s in rng.sample(all_sents, min(3, len(all_sents))):
            X.append(nli_featurise(c.claim, s))
            y.append(idx["neutral"])

    if not X:
        raise ValueError("no NLI training examples")
    return np.stack(X), np.array(y, dtype=np.int64)


def train_all(
    paths: Paths = PATHS,
    claims: pd.DataFrame | None = None,  # noqa: PLR0913
    epochs_rerank: int = 150,
    epochs_nli: int = 250,
    verbose: bool = True,
) -> dict:
    from .evaluation.claims import make_claims  # local import avoids a cycle

    passages = pd.read_parquet(paths.passages)
    bm25, dense = Bm25Index(paths.bm25_db), DenseIndex(paths.dense_dir).load()
    idf = build_idf(passages["text"].tolist())
    if claims is None:
        claims = make_claims(passages, n_per_label=max(40, len(passages) // 20))
    if "split" in claims.columns:
        claims = claims[claims.split == "train"]
    train = claims[claims.label != "NOT_ENOUGH_EVIDENCE"]

    if verbose:
        print(
            f"training on {len(train)} train-split claims over {len(passages):,} passages "
            f"(test-split claims are never seen)"
        )
        print("reranker:")
    pos, neg = reranker_dataset(train, passages, bm25, dense, idf)
    rr = Reranker()
    rr_hist = rr.fit(pos, neg, epochs=epochs_rerank, verbose=verbose)
    rr.save(
        paths.models / "reranker.pt",
        {"pairs": len(pos), "pairwise_accuracy": rr_hist["pairwise_accuracy"]},
    )

    if verbose:
        print("entailment classifier:")
    X, y = nli_dataset(train, passages)
    nli = NliNet()
    nli_hist = nli.fit(X, y, epochs=epochs_nli, verbose=verbose)
    nli.save(
        paths.models / "nli.pt",
        {
            "examples": int(len(X)),
            "train_accuracy": nli_hist["train_accuracy"],
            "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        },
    )
    bm25.close()
    return {
        "reranker_pairs": len(pos),
        "reranker_pairwise_accuracy": rr_hist["pairwise_accuracy"],
        "nli_examples": int(len(X)),
        "nli_train_accuracy": nli_hist["train_accuracy"],
    }
