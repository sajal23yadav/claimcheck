# ClaimCheck

[![tests](https://github.com/sajal23yadav/claimcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/sajal23yadav/claimcheck/actions/workflows/ci.yml)

**Type a scientific claim. Get a verdict, and the exact sentence from a paper that backs it.**

![ClaimCheck refuting a claim with a highlighted quotation from a paper](docs/refuted.png)

Language models are good at producing sentences that look like quotations. ClaimCheck treats that as the main problem: every quote is matched back to the passage it cites, and a verdict left with no real quote is withdrawn.

## Results

54 claims from articles the models never saw in training:

| | Rules baseline | Neural net |
|---|---|---|
| Accuracy | 0.43 | **0.70** |
| Macro F1 | 0.30 | **0.68** |
| F1 on refuted claims | 0.33 | **0.75** |
| Median time per claim | 9.5 ms | 10.0 ms |

The right passage was in the top 10 every time (nDCG@10 0.89). Measured on 2 CPU cores with no GPU; [full log](results/reproduce_fixtures.txt).

> **These figures come from a synthetic library** of 200 generated articles, so read them as a comparison between methods, not as accuracy on real papers. `scripts/get_data.sh` runs the same pipeline on PubMed Central. The LLM judge is tested against a fake server and has no benchmark score yet.

## How it works

```mermaid
flowchart LR
  A[Claim] --> B[BM25 keyword search]
  A --> C[Vector search]
  B --> D[Reciprocal rank fusion]
  C --> D
  D --> E[PyTorch reranker]
  E --> F{Judge}
  F --> G[Quote check]
  G -->|quote found in the paper| H[Verdict with evidence]
  G -->|no quote survives| I[Not enough evidence]
```

1. **Two searches, one list.** Keyword search (SQLite FTS5) finds exact terms such as gene names. Vector search (TF-IDF with SVD) finds paraphrases. Their ranks are fused, because their scores aren't comparable.
2. **A learned reranker.** A small RankNet model orders the passages using 20 features you can inspect.
3. **Three interchangeable judges.** Hand-written rules, a PyTorch entailment net, or any OpenAI-compatible LLM.
4. **The quote check.** It runs after every judge. Half the test claims are true findings with the direction flipped, so matching keywords is not enough to pass.

The reasoning behind each choice is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

```bash
pip install -r requirements.txt
make demo                                   # offline: build the library, train, evaluate
python -m claimcheck --home work verify "zinc supplementation increases fasting blood glucose"
make serve                                  # web page and API on http://127.0.0.1:8000
scripts/get_data.sh work 2000               # use 2,000 real PubMed Central articles instead
```

For the LLM judge, set `OPENAI_API_KEY` and add `--backend llm`. `CLAIMCHECK_LLM_BASE_URL` points it at Groq, Together, vLLM or a local Ollama.

## Two bugs worth telling

- **"Reproducible" wasn't.** The networks drew their starting weights before the random seed was set, so the baseline moved between runs. The weights are now redrawn after seeding, and [a test](tests/test_reproducible.py) trains each model twice to prove it.
- **A question was used as proof.** "We tested whether zinc changes glucose" shares every keyword with the claim but reports nothing. Statements of aim can no longer count as evidence.

## Limits

- It is weakest at admitting it doesn't know: it says "not enough evidence" for only 35% of the claims where that is the right answer.
- Compound claims ("X lowers Y and raises Z") are not split up.
- A verdict describes what the retrieved papers say, not what is true. This is not medical advice.

---
Built with AI assistance (Claude). Every number above comes from running the code in this repository.
