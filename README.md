# ClaimCheck

[![tests](https://github.com/sajal23yadav/claimcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/sajal23yadav/claimcheck/actions/workflows/ci.yml)

**Type a health or biology claim. ClaimCheck searches PubMed Central live and shows the exact sentences that support or contradict it.**

![ClaimCheck's answer to a claim, with highlighted sentences from papers](docs/live.png)

The reader is PubMedBERT, a language model Microsoft trained on PubMed abstracts and PubMed Central full text. I fine-tuned it on 11,979 pairs of real claims and sentences, mostly labelled by people. Every quote it shows is matched back to the paper it came from.

## Results

**Reading one sentence.** Does it support the claim, contradict it, or neither? All claims were kept out of training.

| Test | ClaimCheck | Always "neither" |
|---|---|---|
| HealthVer, 1,823 pairs | **73.7%** (macro F1 0.72) | 39.9% |
| SciFact, 336 pairs with no text seen in training | **79.8%** (macro F1 0.74) | 52.1% |
| 30 hand-written trick pairs | **27 of 30** | 11 of 30 |

Nearly every HealthVer test *sentence* also appears in its training file beside a different claim, so SciFact is the fairer test.

**The whole system.** Given only the claim, can it search PubMed Central and reach the right answer?

| Claims | Answered | Right when it answered |
|---|---|---|
| 188 SciFact claims written by scientists | 104 | **80%** (always saying "support" would get 69%) |
| 10 true claims with settled answers, first seen in the final test | 9 | **8 of 9** |
| 10 false claims with settled answers, first seen in the final test | 6 | **2 of 6** |

**So it is good at finding evidence for true claims and poor at exposing false ones.** In that final test it said papers mostly support "fluoride in drinking water causes cancer", after reading sentences about bone fractures. That is why there is no public demo.

Full logs: [training](results/real/training.log), [sentence pairs](results/real/live-pairs.log), [SciFact](results/real/live-score.log), [final 20 claims](results/real/live-fresh.log).

## How it works

```mermaid
flowchart LR
  A[Claim] --> B[Search PubMed Central]
  B --> C[Read 12 full papers]
  C --> D[Keep on-topic sentences]
  D --> E[PubMedBERT reads each one]
  E --> F[One vote per paper]
  F --> G[Quote check]
  G --> H[Verdict with evidence]
```

- **Direction words are left out of the search.** Searching for "zinc *lowers* glucose" would hide the papers that found it doesn't.
- **Reviews first.** Systematic reviews are searched for separately and count double.
- **One vote per paper.** A paper that repeats its finding in three sections counts once. If papers disagree, the answer is "no clear answer" with both sides shown.
- **Retracted papers are skipped.**
- **Training runs on GitHub Actions.** The [train workflow](.github/workflows/train.yml) downloads the data, fine-tunes, scores the exact file it publishes and commits the logs.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What went wrong, and what I changed

1. **A good score hid a dangerous model.** The first version scored 79% on HealthVer, then told me hydroxychloroquine reduces COVID deaths. It counted any on-topic sentence as proof, even "Metformin is widely prescribed". It got 19 of 30 trick pairs.
2. **I changed the data, not the model.** I added 4,221 real background sentences labelled "neither", capped how often a popular claim appears, and mirrored claims ("lowers" to "raises"). Trick pairs rose to 27 of 30. HealthVer fell to 74%, partly because its own labels are lenient about such sentences.
3. **The same file gave different answers on different processors.** Compressed to 8 bits, the model overflowed on older CPUs and answered "contradicts" to everything. Weights now use 7 bits, which cannot overflow, and the model refuses to start if it fails a self-test.
4. **Early studies are often wrong.** Counting papers equally made ivermectin look effective. Systematic reviews now come first, the newest ones win, and only a paper's own abstract and conclusions count.

## Run it

```bash
pip install -r requirements.txt
python -m claimcheck live "Metformin lowers blood glucose in type 2 diabetes"
python -m claimcheck serve --live       # the website, on http://127.0.0.1:8000
make test                               # 61 tests, no network needed
```

The model (110 MB) downloads on first use. To retrain it, run the train workflow from the Actions tab.

`make demo` runs an older offline version, with its own index, reranker and judges, on 200 generated articles. It shows the retrieval stack, not accuracy on real papers.

## Limits

- **It counts papers. It can't tell you what is true.** Mobile phones and brain tumours, or convalescent plasma for COVID, come out "supported" because published papers say so.
- It reads one sentence at a time, so it misses findings spread across several, and it sometimes misreads numbers ("risk ratio 0.97").
- It sees open-access papers only.
- The 20 claims in the final test are few. Treat those counts as a warning, not a precise rate.
- It is a student project, not medical advice.

---
Training data: [HealthVer](https://github.com/sarrouti/HealthVer) (Sarrouti et al. 2021, CC BY 4.0) and [SciFact](https://github.com/allenai/scifact) (Wadden et al. 2020, claims CC BY-NC 2.0, so the trained model is for non-commercial use). Papers come from [PubMed Central](https://pmc.ncbi.nlm.nih.gov/) through NCBI's E-utilities.

Built with AI assistance (Claude). Every number above comes from running the code in this repository.
