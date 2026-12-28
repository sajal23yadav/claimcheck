# ClaimCheck architecture

ClaimCheck runs in two modes that share the parser, the verdict types and the
quote check.

- **Live** (`claimcheck/live.py`, the website): every claim is a fresh search of
  PubMed Central, read by a fine-tuned PubMedBERT. Nothing is stored.
- **Offline** (`claimcheck/pipeline.py`): a local index, a learned reranker and a
  small net that train in seconds. It exists to show the retrieval stack and to
  run with no network at all.

## Live mode

**Search.** NCBI's E-utilities, strict first: every topic word in the title or
abstract, then anywhere in the paper, then the subject plus any of the rest.
Direction words ("reduces", "increases") are left out of the query. Searching for
"zinc lowers glucose" would hide the papers that found it doesn't. Systematic reviews are
searched for first, and the newest six of the 20 most relevant go to the front.

**Read.** One request returns the full text of the 12 best matches. Retraction
notices and retracted papers are dropped, and methods sections are skipped.
Only abstracts and conclusions vote when there are enough of them, because
introductions retell other papers. Background sentences ("X is widely used") are
dropped, and so are papers that never name the claim's subject. The 32 sentences covering most of the claim's topic words go on, at most five a paper.

**Judge.** PubMedBERT was pretrained on PubMed abstracts and PubMed Central full
text. `training/finetune.py` teaches it to label a (claim, sentence) pair as
support, refute or neutral, on pairs labelled by people, plus real background
sentences labelled neutral. It is exported to int8
ONNX so the site needs neither a GPU nor PyTorch.

**Weigh.** One vote per paper, using its clearest sentence, so a paper that repeats
its finding in three sections doesn't count three times. Reviews count double. If the two sides are
close, the answer is "no clear answer" with both sides shown.

**Training runs on GitHub Actions**, not on anyone's laptop. The workflow scores
the exact file it publishes, on claims kept out of training, and commits the logs.

---

The rest of this document covers offline mode.

## The shape of the problem

Verifying a claim against the literature is three problems wearing one coat:

1. **Find** the handful of passages out of millions that bear on the claim.
2. **Read** them well enough to tell support from refutation — which turns on
   direction words and negation, not keyword overlap.
3. **Prove it** — produce evidence a human can check in one click.

Each stage has a different cost profile, so each gets a different tool.

## Pipeline

```
claim ──► retrieve (cheap, recall-oriented) ──► rerank (medium) ──► adjudicate (expensive)
             ~10 ms over 10³–10⁶ passages        ~1 ms/50 docs       4 ms local · ~1 s LLM
```

The budget argument: an LLM call costs roughly 100× a local rerank and 10,000×
a BM25 lookup. So the pipeline spends cheap operations to make the expensive
one rare — the same reason a search engine has a candidate generator.

## Retrieval: why two retrievers and RRF

BM25 fails on vocabulary mismatch ("turmeric" vs "curcumin"). Dense vectors fail
on rare exact tokens (gene names, dosages, accession numbers). Each covers the
other's blind spot, so both run and their *ranks* are fused:

```
score(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_dense(d)),  k = 60
```

Ranks rather than scores, because BM25 magnitudes and cosine similarities live
on different, corpus-dependent scales — averaging them means silently weighting
one retriever by corpus statistics. RRF needs no tuning and bounds the influence
of any single retriever.

**BM25** is SQLite FTS5: the standard library implements Okapi BM25, the index
is one file, and there is no service to run. Porter stemming matters here —
"reduces", "reduced" and "reduction" must hit the same posting list.

**Dense** defaults to TF-IDF → truncated SVD (LSA), which trains in seconds and
downloads nothing. `DenseIndex(encoder="sbert")` swaps in sentence-transformers
when a model is available. Search is an exact matmul over L2-normalised
vectors: at ≤10⁶ passages that beats an ANN index on both latency and
simplicity, and the interface does not change when you outgrow it.

## Reranking: a learned ordering

Fusion gets the right passage into the top 50; the reranker puts it at the top.
It is a 3-layer MLP over 20 features, trained with the **RankNet pairwise
objective**:

```
loss = BCE(score(positive) − score(negative), 1)
```

Pairwise rather than pointwise because the task is ordering, not calibration —
we never need to know that a passage scores 0.73, only that it beats the others.

Negatives are sampled **from what retrieval actually returned** for that claim,
not at random. Random negatives are trivially separable and teach the model
nothing about the decision it faces at inference time.

The 20 features are deliberately hand-built and listed in
`rerank/features.py`: retrieval scores and reciprocal ranks, IDF-weighted claim
coverage, numeric agreement, section type one-hot, negation mismatch, hedging
density. Two reasons over an end-to-end cross-encoder: it trains on CPU in
seconds, and when it ranks something badly you can see which feature did it.

## Adjudication and the grounding rule

The three backends share one interface and one non-negotiable rule: **every
quote must appear verbatim in the passage it cites.**

`check_grounding()` normalises both sides (NFKC, case, punctuation) and does a
substring test. Evidence that fails is discarded. If discarding leaves a
SUPPORTED or REFUTED verdict with nothing behind it, the verdict is downgraded
to NOT_ENOUGH_EVIDENCE and the model's own reasoning is preserved in `notes`
for debugging.

This is the single most important component in the project. A language model
asked to justify a claim will, when the evidence is thin, produce a fluent
sentence that sounds like a quotation and is not one. Grounding converts that
failure from an invisible lie into a visible abstention.

### The LLM backend

Prompt design follows from the same worry (`verify/llm.py`):

- the system prompt forbids outside knowledge and requires verbatim quotes;
- passages are numbered so evidence can be bound to a source;
- `response_format: json_object` and `temperature: 0`;
- a passage about a different population/intervention/outcome is defined as
  *not* evidence, with an explicit instruction to prefer abstention.

Being OpenAI-compatible means the same code points at OpenAI, Together, Groq,
vLLM or a local Ollama server by changing one environment variable.

### The PyTorch entailment backend

A 3-class net (support/refute/neutral) over 15 features comparing claim and
sentence: polarity agreement and conflict, negation parity, numeric relative
difference, content-word coverage, hedging. Class weights are applied because
most retrieved sentences are neutral and an unweighted model learns to answer
"neutral" every time.

It exists so the system has a learned adjudicator that costs nothing to run and
works with no API key — and so the LLM has something honest to be compared
against.

## Evaluation

The live judge is scored on two public, human-labelled sets (HealthVer and
SciFact). Offline mode has no such labels for a fresh corpus, so its harness
builds a claim set from the corpus and says so loudly:

| label | construction |
|---|---|
| SUPPORTED | a Results/Abstract finding sentence, rewritten into a standalone claim |
| REFUTED | the same claim with its direction flipped or its effect size changed, gold evidence unchanged |
| NOT_ENOUGH_EVIDENCE | a true claim evaluated with its source article withheld |

The REFUTED split is the discriminating one. A keyword system scores ~0 on it
because the flipped claim retrieves exactly the same passage; only a system that
reads direction gets it right. That is visible in the results: the rule baseline
manages 0.333 F1 on REFUTED, the learned backend 0.750.

**Split by article, not by row.** `split_for()` hashes the PMCID, so every claim
from a paper lands on the same side. A row-level split would put a paraphrase of
the test claim in the training set and inflate every number.

Metrics reported: per-class precision/recall/F1 and macro F1, retrieval
recall@k / MRR / nDCG@10, **grounding rate**, and latency p50/p95.

## What would change at 10× and 100×

| scale | what breaks | fix |
|---|---|---|
| 10⁶ passages | brute-force dense search (~1 s/query) | HNSW or IVF-PQ behind `DenseIndex.search` |
| 10⁷ passages | SQLite FTS5 write throughput | shard by journal/year, or move to Tantivy/Lucene |
| many users | model reloaded per process | load once in the FastAPI lifespan, add a request queue |
| LLM backend | cost and p99 | cache verdicts by (claim hash, passage id set); route to the LLM only when the local net is uncertain |

## Deliberate omissions

- **No claim decomposition.** "X reduces Y and improves Z" should be split into
  two claims and verified separately. It isn't, and compound claims are a known
  failure mode.
- **No study-quality weighting.** A case report counts the same as a
  meta-analysis. Fixing this properly needs publication-type metadata and a
  weighting scheme worth its own project.
- **No temporal reasoning.** A 2008 finding overturned in 2015 still counts as
  support. Live mode drops retracted papers, offline mode does not.
