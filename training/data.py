"""Real, human-labelled (claim, evidence sentence) pairs. Nothing here is generated.

HealthVer (Sarrouti et al. 2021, CC BY 4.0)  health claims people searched for, each paired with
    sentences from papers and labelled by annotators. Split by claim, as published.
SciFact   (Wadden et al. 2020, claims CC BY-NC 2.0)  claims written by scientists from citations,
    with the exact sentences that support or contradict them.
"""

from __future__ import annotations

import csv
import io
import json
import random
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

from claimcheck.live import CLASSES
from claimcheck.text import tokens

HEALTHVER = "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_{}.csv"
SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
_HV = {"Supports": "support", "Refutes": "refute", "Neutral": "neutral"}
_SF = {"SUPPORT": "support", "CONTRADICT": "refute"}

Pair = tuple[str, str, int]  # claim, sentence, index into CLASSES


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def healthver(split: str) -> list[Pair]:
    rows = csv.DictReader(io.StringIO(_get(HEALTHVER.format(split)).decode("utf-8")))
    return [
        (r["claim"].strip(), r["evidence"].strip(), CLASSES.index(_HV[r["label"]]))
        for r in rows
        if r["claim"].strip() and r["evidence"].strip()
    ]


def scifact_raw(cache: Path) -> dict[str, list[dict]]:
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / "scifact.tar.gz"
    if not tar.exists():
        tar.write_bytes(_get(SCIFACT))
    out = {}
    with tarfile.open(tar) as t:
        for name in ("claims_train", "claims_dev", "corpus"):
            f = t.extractfile(f"data/{name}.jsonl")
            out[name] = [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line]
    return out


def scifact(raw: dict, split: str, seed: int = 0) -> list[Pair]:
    """Rationales are support or refute. Neutral pairs come from the abstracts a claim cites: the
    sentence sharing most words with the claim, which is the easiest one to mistake for evidence,
    plus one at random."""
    rng = random.Random(seed)
    corpus = {str(d["doc_id"]): d["abstract"] for d in raw["corpus"]}
    out: list[Pair] = []
    for c in raw[f"claims_{split}"]:
        words = set(tokens(c["claim"]))
        for doc in map(str, c["cited_doc_ids"]):
            abstract = corpus.get(doc, [])
            sets = c["evidence"].get(doc, [])
            used = set()
            for ev in sets:
                used |= set(ev["sentences"])
                text = " ".join(abstract[i].strip() for i in sorted(ev["sentences"]))
                out.append((c["claim"], text, CLASSES.index(_SF[ev["label"]])))
            if sets:
                continue  # its other sentences may still lean one way, so they are not safe neutrals
            rest = [i for i in range(len(abstract)) if i not in used]
            if rest:
                rest.sort(key=lambda i: -len(words & set(tokens(abstract[i]))))
                pick = {rest[0], rng.choice(rest)}
                out += [(c["claim"], abstract[i].strip(), 2) for i in sorted(pick)]
    return out


def describe(name: str, pairs: list[Pair]) -> str:
    n = Counter(CLASSES[y] for *_, y in pairs)
    return f"{name:<16}{len(pairs):>6} pairs  {len({c for c, *_ in pairs}):>5} claims  {dict(n)}"


def main() -> None:
    """How independent are the tests? Print what they share with the training pairs."""
    raw = scifact_raw(Path("artifacts/cache"))
    train = healthver("train") + scifact(raw, "train")
    for name, test in (("HealthVer test", healthver("test")), ("SciFact dev", scifact(raw, "dev"))):
        print(describe(name, test))
        for what, i in (("claims", 0), ("sentences", 1)):
            seen = {" ".join(tokens(p[i])) for p in train}
            hit = sum(" ".join(tokens(p[i])) in seen for p in test)
            print(f"    pairs whose {what[:-1]} is also in a training file: {hit} of {len(test)}")


if __name__ == "__main__":
    main()
