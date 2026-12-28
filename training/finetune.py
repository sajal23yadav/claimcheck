"""Fine-tune PubMedBERT to say whether a sentence supports, refutes or is neutral on a claim.

    python -m training.finetune --out artifacts

The base model was pretrained by Microsoft on PubMed abstracts and PubMed Central full text. This
adds the skill it lacks, on real claims labelled by people, then exports an int8 ONNX file and
scores *that* file, because that is the one the website runs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from claimcheck.live import CLASSES
from claimcheck.text import tokens
from claimcheck.verify.torch_nli import NliNet, featurise
from claimcheck.verify.transformer import MAX_TOKENS, TransformerJudge

from .checklist import PAIRS
from .data import (
    background_pairs,
    cap_per_claim,
    describe,
    healthver,
    is_background,
    mirrored,
    scifact,
    scifact_raw,
)

BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
SEED = 20261228


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    per = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)[2]
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f), 4),
        "f1": {c: round(float(v), 4) for c, v in zip(CLASSES, per, strict=True)},
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def show(name: str, s: dict) -> None:
    per = "  ".join(f"{k} {v:.3f}" for k, v in s["f1"].items())
    print(f"{name:<34} acc {s['accuracy']:.3f}  macro F1 {s['macro_f1']:.3f}  ({per})", flush=True)


def key(claim: str) -> str:
    return " ".join(tokens(claim))


def labels(pairs) -> np.ndarray:
    return np.array([y for *_, y in pairs])


@torch.no_grad()
def predict(model, tok, pairs, batch: int = 32) -> np.ndarray:
    model.eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = np.zeros(len(pairs), dtype=int)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        enc = tok(
            [pairs[j][0] for j in idx],
            [pairs[j][1] for j in idx],
            truncation=True,
            max_length=MAX_TOKENS,
            padding=True,
            return_tensors="pt",
        )
        out[idx] = model(**enc).logits.argmax(1).numpy()
    return out


def batches(pairs, size: int, rng: random.Random):
    """Shuffled, but with similar lengths together so little time goes on padding."""
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    out = []
    for i in range(0, len(idx), size * 50):
        pool = sorted(idx[i : i + size * 50], key=lambda j: len(pairs[j][0]) + len(pairs[j][1]))
        out += [pool[j : j + size] for j in range(0, len(pool), size)]
    rng.shuffle(out)
    return out


def finetune(train, dev, epochs: int, lr: float, size: int):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(CLASSES), attn_implementation="eager"
    )
    # The lowest layers read vocabulary and word order, which PubMed already taught them.
    for part in (model.bert.embeddings, *model.bert.encoder.layer[:3]):
        part.requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1 and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=lr
    )
    steps = epochs * -(-len(train) // size)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    best, state, history, t0 = -1.0, None, [], time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        plan = batches(train, size, rng)
        for step, idx in enumerate(plan, 1):
            enc = tok(
                [train[j][0] for j in idx],
                [train[j][1] for j in idx],
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            )
            loss = model(**enc, labels=torch.tensor([train[j][2] for j in idx])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += float(loss.detach())
            if step % 50 == 0:
                mins = (time.time() - t0) / 60
                print(
                    f"  epoch {epoch + 1} step {step}/{len(plan)}  loss {total / step:.3f}  {mins:.0f} min",
                    flush=True,
                )
        f1 = {}
        for name, pairs in dev.items():
            s = score(labels(pairs), predict(model, tok, pairs))
            f1[name] = s["macro_f1"]
            show(f"epoch {epoch + 1}, {name}", s)
        history.append({"epoch": epoch + 1, "loss": total / len(plan), "dev_macro_f1": f1})
        if np.mean(list(f1.values())) > best:  # the test sets are scored once, at the end
            best = np.mean(list(f1.values()))
            state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, tok, history


def export(model, tok, out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.config.return_dict = False
    enc = tok(["a claim"], ["a sentence"], return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    full = out / "model.fp32.onnx"
    torch.onnx.export(
        model,
        tuple(enc[n] for n in names),
        str(full),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={**{n: {0: "batch", 1: "tokens"} for n in names}, "logits": {0: "batch"}},
        opset_version=17,
    )
    quantize_dynamic(
        str(full),
        str(out / "model.int8.onnx"),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,  # without it, CPUs lacking VNNI overflow and quietly answer wrongly
    )
    full.unlink()
    model.config.return_dict = True
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only N training pairs (smoke test)")
    args = ap.parse_args()

    raw = scifact_raw(args.out / "cache")
    hv = {s: healthver(s) for s in ("train", "dev", "test")}
    sf_train, sf_dev = scifact(raw, "train"), scifact(raw, "dev")
    for name, pairs in [
        *((f"HealthVer {k}", v) for k, v in hv.items()),
        ("SciFact train", sf_train),
        ("SciFact dev", sf_dev),
    ]:
        print(describe(name, pairs))
    # A few claims appear in both a training and a test file. Keep them for testing only.
    held_out = {key(c) for c, *_ in hv["test"] + sf_dev}
    # A tenth of SciFact's training claims choose the best epoch, together with HealthVer's dev set.
    sf_claims = sorted({c for c, *_ in sf_train})
    random.Random(SEED).shuffle(sf_claims)
    sf_val_claims = set(sf_claims[: len(sf_claims) // 10])
    sf_val = [p for p in sf_train if p[0] in sf_val_claims]
    clean_hv = [p for p in hv["train"] if p[2] == 2 or not is_background(p[1])]
    parts = {
        "HealthVer": cap_per_claim(clean_hv, 5, SEED),
        "SciFact": [p for p in sf_train if p[0] not in sf_val_claims],
    }
    parts["mirrored"] = mirrored(parts["HealthVer"] + parts["SciFact"])
    pool = [s for _, s, _ in hv["train"]] + [s for d in raw["corpus"] for s in d["abstract"]]
    parts["background"] = background_pairs(
        sorted({c for k in ("HealthVer", "SciFact") for c, *_ in parts[k]}), pool
    )
    print("\ntraining mix")
    for name, pairs in parts.items():
        print("  " + describe(name, pairs))
    train = [p for pairs in parts.values() for p in pairs if key(p[0]) not in held_out]
    report_mix = {name: len(pairs) for name, pairs in parts.items()}
    dev = {
        "HealthVer dev": [p for p in hv["dev"] if key(p[0]) not in held_out],
        "SciFact val": sf_val,
    }
    if args.limit:
        train = random.Random(SEED).sample(train, args.limit)

    seen = {s for _, s, _ in train}
    fresh = [p for p in hv["test"] if p[1] not in seen]
    tests = {
        "healthver_test": hv["test"],
        "healthver_test_new_sentences": fresh,
        "scifact_dev": sf_dev,
        "checklist": PAIRS,
    }
    report: dict = {"base_model": BASE, "train_pairs": len(train), "mix": report_mix, "results": {}}

    print("\nbaselines, trained on the same pairs", flush=True)
    net = NliNet()
    net.fit(
        np.stack([featurise(c, s) for c, s, _ in train]), labels(train), epochs=60, verbose=False
    )
    for name, pairs in tests.items():
        y = labels(pairs)
        common = score(y, np.full(len(y), 2))
        small = score(
            y, net.predict_proba(np.stack([featurise(c, s) for c, s, _ in pairs])).argmax(1)
        )
        report["results"][name] = {"always_neutral": common, "feature_net": small}
        show(f"always neutral, {name}", common)
        show(f"15-feature net, {name}", small)

    print(f"\nfine-tuning on {len(train):,} pairs, {torch.get_num_threads()} threads", flush=True)
    t0 = time.time()
    model, tok, report["history"] = finetune(train, dev, args.epochs, args.lr, args.batch)
    report["train_minutes"] = round((time.time() - t0) / 60, 1)

    print("\nPubMedBERT on held-out claims", flush=True)
    for name, pairs in tests.items():
        s = score(labels(pairs), predict(model, tok, pairs))
        report["results"][name]["pubmedbert"] = s
        show(name, s)

    model.half().save_pretrained(args.out / "full")  # kept, so a later export needs no retraining
    model.float()
    export(model, tok, args.out)
    judge = TransformerJudge(args.out, check=False)
    report["model_mb"] = round((args.out / "model.int8.onnx").stat().st_size / 1e6, 1)
    print(f"\nthe int8 file the website runs ({report['model_mb']} MB)", flush=True)
    for name, pairs in tests.items():
        s = score(labels(pairs), judge.predict_pairs([(c, t) for c, t, _ in pairs], 32).argmax(1))
        report["results"][name]["pubmedbert_int8"] = s
        show(name, s)
    (args.out / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
