"""Command line. `python -m claimcheck --help`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import PATHS, VERIFY, Paths
from .corpus import build as build_corpus
from .index.bm25 import Bm25Index
from .index.dense import DenseIndex


def _paths(args) -> Paths:
    return Paths(root=Path(args.home)) if args.home else PATHS


# --------------------------------------------------------------- commands
def cmd_fetch(args) -> int:
    from .ingest import pmc

    p = _paths(args)
    p.ensure()
    try:
        files = pmc.download(p.raw, limit=args.limit, prefix=pmc.PREFIXES[args.subset])
        print(f"downloaded {len(files)} articles -> {p.raw}")
        return 0
    except pmc.SourceUnavailable as exc:
        print(f"PMC unreachable: {exc}", file=sys.stderr)
        print("run `python -m claimcheck fixtures` to work offline", file=sys.stderr)
        return 2


def cmd_fixtures(args) -> int:
    from .ingest.fixtures import write

    p = _paths(args)
    p.ensure()
    files = write(p.raw, n=args.n)
    print(f"wrote {len(files)} synthetic fixture articles -> {p.raw}")
    return 0


def cmd_build(args) -> int:
    p = _paths(args)
    p.ensure()
    df = build_corpus(p.raw, p.passages)
    print("indexing BM25 ...")
    bm = Bm25Index(p.bm25_db)
    bm.build(df)
    bm.close()
    print("indexing dense ...")
    DenseIndex(p.dense_dir, encoder=args.encoder).build(df)
    print(f"indexes written to {p.root}")
    return 0


def cmd_train(args) -> int:
    from .training import train_all

    p = _paths(args)
    p.ensure()
    cp = p.root / "claims.parquet"
    claims = pd.read_parquet(cp) if cp.exists() else None
    if claims is not None:
        print(f"using {cp} ({(claims.split == 'train').sum()} train claims)")
    stats = train_all(
        p, claims=claims, epochs_rerank=args.epochs_rerank, epochs_nli=args.epochs_nli
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_claims(args) -> int:
    from .evaluation.claims import make_claims

    p = _paths(args)
    df = make_claims(pd.read_parquet(p.passages), n_per_label=args.n)
    out = Path(args.out) if args.out else p.root / "claims.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df)} claims -> {out}")
    print(df.label.value_counts().to_string())
    return 0


def cmd_eval(args) -> int:
    from .evaluation.claims import make_claims
    from .evaluation.harness import format_report, run
    from .pipeline import ClaimCheck

    p = _paths(args)
    claims_path = Path(args.claims) if args.claims else p.root / "claims.parquet"
    claims = (
        pd.read_parquet(claims_path)
        if claims_path.exists()
        else make_claims(pd.read_parquet(p.passages), n_per_label=args.n)
    )
    if "split" in claims.columns and not args.all_claims:
        claims = claims[claims.split == "test"]
        print(
            f"evaluating on {len(claims)} held-out claims "
            f"(articles unseen by the reranker and the classifier)"
        )
    cc = ClaimCheck(p)
    report = run(cc, claims, args.backends.split(","), p.reports / "eval.json")
    cc.close()
    print(format_report(report))
    print(f"\nfull report: {p.reports / 'eval.json'}")
    return 0


def cmd_verify(args) -> int:
    from .pipeline import ClaimCheck

    p = _paths(args)
    cc = ClaimCheck(p)
    v = cc.verify(args.claim, backend=args.backend)
    cc.close()
    if args.json:
        print(json.dumps(v.to_dict(), indent=2))
        return 0
    print(f"\nCLAIM   {v.claim}")
    print(
        f"VERDICT {v.label.value}  (confidence {v.confidence:.2f}, "
        f"{v.backend}, {v.latency_ms:.0f} ms)"
    )
    if v.notes:
        print(f"NOTES   {v.notes}")
    print("\nEVIDENCE")
    for e in v.evidence:
        print(f"  [{e.stance:<7}] {e.pmcid} ({e.section})  score {e.score:.2f}")
        print(f'      "{e.quote[:220]}"')
        print(f"      {e.url}")
    if not v.evidence:
        print("  (none)")
    return 0


def cmd_live(args) -> int:
    from .live import LiveClaimCheck, SourceUnavailable
    from .verify.transformer import TransformerJudge

    try:
        r = LiveClaimCheck(TransformerJudge()).check(args.claim)
    except SourceUnavailable as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(r.to_dict(), indent=2))
        return 0
    v = r.verdict
    print(f"\n{v.label.value}  (confidence {v.confidence:.2f}, {len(r.papers)} papers read)")
    if v.notes:
        print(v.notes)
    for e in v.evidence:
        print(f'\n  [{e.stance} {e.score:.2f}] "{e.quote}"\n  {e.title}\n  {e.url}')
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    if args.live:
        from .service.live_api import create_live_app

        uvicorn.run(create_live_app(), host=args.host, port=args.port, log_level="info")
        return 0

    from .service.api import create_app

    uvicorn.run(create_app(_paths(args)), host=args.host, port=args.port, log_level="info")
    return 0


# ------------------------------------------------------------------ parser
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("claimcheck", description=__doc__)
    ap.add_argument("--home", default="", help="working directory (default: ./work)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download articles from the PMC Open Access Subset")
    f.add_argument("--limit", type=int, default=2000)
    f.add_argument("--subset", choices=["comm", "noncomm"], default="comm")
    f.set_defaults(fn=cmd_fetch)

    x = sub.add_parser("fixtures", help="write a synthetic corpus so everything runs offline")
    x.add_argument("--n", type=int, default=200)
    x.set_defaults(fn=cmd_fixtures)

    b = sub.add_parser("build", help="parse XML, chunk, and build both indexes")
    b.add_argument("--encoder", choices=["lsa", "sbert"], default="lsa")
    b.set_defaults(fn=cmd_build)

    t = sub.add_parser("train", help="fit the reranker and the entailment classifier")
    t.add_argument("--epochs-rerank", type=int, default=150)
    t.add_argument("--epochs-nli", type=int, default=250)
    t.set_defaults(fn=cmd_train)

    c = sub.add_parser("claims", help="generate a labelled claim set")
    c.add_argument("--n", type=int, default=60, help="claims per label")
    c.add_argument("--out", default="")
    c.set_defaults(fn=cmd_claims)

    e = sub.add_parser("eval", help="score retrieval and every backend")
    e.add_argument("--backends", default="rules,torch")
    e.add_argument("--claims", default="")
    e.add_argument("--n", type=int, default=60)
    e.add_argument(
        "--all-claims", action="store_true", help="score train+test instead of the held-out split"
    )
    e.set_defaults(fn=cmd_eval)

    v = sub.add_parser("verify", help="verify one claim")
    v.add_argument("claim")
    v.add_argument("--backend", default=VERIFY.backend, choices=["rules", "torch", "llm"])
    v.add_argument("--json", action="store_true")
    v.set_defaults(fn=cmd_verify)

    lv = sub.add_parser("live", help="check one claim against PubMed Central, live")
    lv.add_argument("claim")
    lv.add_argument("--json", action="store_true")
    lv.set_defaults(fn=cmd_live)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--live", action="store_true", help="the website, backed by live PubMed Central")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
