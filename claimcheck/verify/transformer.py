"""PubMedBERT, fine-tuned to read (claim, sentence) pairs, run with ONNX Runtime.

Training is in training/finetune.py. The files come from this repository's `model` release and are
fetched on first use, so nothing has to be installed by hand. Needs only numpy, tokenizers and
onnxruntime: no PyTorch at inference time.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

RELEASE = "https://github.com/sajal23yadav/claimcheck/releases/download/model"
FILES = ("model.int8.onnx", "tokenizer.json")
MAX_TOKENS = 128


def model_dir() -> Path:
    """Where the model lives, downloading it if it is not there yet."""
    configured = os.environ.get("CLAIMCHECK_MODEL_DIR")
    root = Path(configured) if configured else Path(tempfile.gettempdir()) / "claimcheck-model"
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = root / name
        if not target.exists():
            part = target.with_suffix(f".{os.getpid()}.part")
            with (
                urllib.request.urlopen(f"{RELEASE}/{name}", timeout=120) as r,
                part.open("wb") as f,
            ):
                shutil.copyfileobj(r, f)
            part.replace(target)  # never leave a half-written model behind
    return root


class TransformerJudge:
    name = "pubmedbert"

    def __init__(self, path: Path | None = None, threads: int = 0, check: bool = True):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = path or model_dir()
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
        )

        if check:
            self.self_test()

    def self_test(self) -> None:
        """Refuse to start if known answers come out wrong. An int8 model on a CPU it doesn't suit
        still runs and still returns confident-looking numbers, so nothing else would notice."""
        claim = "Metformin lowers blood glucose in type 2 diabetes."
        known = [
            "Metformin significantly reduced fasting glucose compared with placebo.",
            "Metformin did not reduce blood glucose in patients with type 2 diabetes.",
            "Participants were recruited from twelve clinics.",
        ]
        got = self.predict(claim, known).argmax(1).tolist()
        if got != [0, 1, 2]:
            raise RuntimeError(f"the model failed its self-test on this machine: {got}")

    def predict(self, claim: str, sentences: list[str], batch: int = 8) -> np.ndarray:
        return self.predict_pairs([(claim, s) for s in sentences], batch)

    def predict_pairs(self, pairs: list[tuple[str, str]], batch: int = 8) -> np.ndarray:
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for i in range(0, len(order), batch):  # similar lengths together, so little padding
            idx = order[i : i + batch]
            enc = self.tok.encode_batch([pairs[j] for j in idx])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            }
            logits = self.session.run(None, feed)[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            out[idx] = e / e.sum(1, keepdims=True)
        return out
