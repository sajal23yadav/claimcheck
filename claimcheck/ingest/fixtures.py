"""A small synthetic corpus so the whole pipeline runs with no network.

These are NOT real papers. Every fixture is generated from templates with
invented identifiers (PMCFIX*), invented journals and invented findings, and
every record carries a SYNTHETIC marker. They exist so that tests, CI and a
first run on a laptop behave exactly like a run over real PMC data.
"""

from __future__ import annotations

import random
from pathlib import Path

from ..config import SEED

AGENTS = [
    "curcumin",
    "metformin",
    "resveratrol",
    "atorvastatin",
    "melatonin",
    "omega-3 fatty acids",
    "vitamin D",
    "probiotic strain LB-21",
    "caffeine",
    "quercetin",
    "rapamycin",
    "zinc supplementation",
    "berberine",
    "allopurinol",
]
OUTCOMES = [
    "systemic inflammation",
    "fasting blood glucose",
    "tumour volume",
    "LDL cholesterol",
    "sleep latency",
    "gut microbial diversity",
    "cognitive decline",
    "blood pressure",
    "insulin sensitivity",
    "muscle protein synthesis",
    "oxidative stress markers",
    "joint pain scores",
]
MODELS = [
    "in a randomised controlled trial of {n} adults",
    "in a murine model of chronic disease",
    "in a prospective cohort of {n} participants",
    "in an open-label pilot study of {n} patients",
]
DIRECTIONS = [("reduced", "a reduction"), ("increased", "an increase")]
JOURNALS = [
    "Journal of Synthetic Trials",
    "Fixture Medicine",
    "Open Test Biology",
    "Archives of Example Research",
]

_TEMPLATE = """<?xml version="1.0"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
 <front>
  <journal-meta><journal-title>{journal}</journal-title></journal-meta>
  <article-meta>
   <article-id pub-id-type="pmc">{pmcid}</article-id>
   <article-id pub-id-type="doi">10.0000/synthetic.{num}</article-id>
   <title-group><article-title>{title}</article-title></title-group>
   <pub-date><year>{year}</year></pub-date>
   <permissions><license license-type="open-access"
     xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
   <abstract><p>{abstract}</p></abstract>
  </article-meta>
 </front>
 <body>
  <sec><title>Introduction</title><p>{intro}</p></sec>
  <sec><title>Methods</title><p>{methods}</p></sec>
  <sec><title>Results</title><p>{results}</p></sec>
  <sec><title>Discussion</title><p>{discussion}</p></sec>
  <sec><title>References</title><p>SYNTHETIC FIXTURE - not a real reference list.</p></sec>
 </body>
</article>
"""


def generate(n: int = 60, seed: int = SEED) -> list[tuple[str, str]]:
    """Return ``n`` (pmcid, jats_xml) pairs."""
    rng = random.Random(seed)
    docs: list[tuple[str, str]] = []
    for i in range(n):
        agent, outcome = rng.choice(AGENTS), rng.choice(OUTCOMES)
        verb, noun = rng.choice(DIRECTIONS)
        pct = rng.choice([8, 12, 15, 18, 21, 24, 27, 31, 36, 42])
        n_part = rng.choice([24, 48, 96, 120, 180, 240, 360])
        model = rng.choice(MODELS).format(n=n_part)
        year = str(rng.choice([2019, 2020, 2021, 2022, 2023]))
        pmcid = f"PMCFIX{100000 + i}"
        finding = f"{agent} {verb} {outcome} by {pct}% {model}"
        docs.append(
            (
                pmcid,
                _TEMPLATE.format(
                    journal=rng.choice(JOURNALS),
                    pmcid=pmcid.removeprefix("PMC"),
                    num=i,
                    year=year,
                    title=f"Effect of {agent} on {outcome}: a synthetic fixture study",
                    abstract=(
                        f"SYNTHETIC FIXTURE. Background: the effect of {agent} on {outcome} "
                        f"is debated. Methods: we evaluated {agent} {model}. Results: {finding}. "
                        f"Conclusion: {agent} appears to have {noun} in {outcome}."
                    ),
                    intro=(
                        f"Previous work on {outcome} has been inconsistent. We tested whether "
                        f"{agent} changes {outcome}."
                    ),
                    methods=(
                        f"Participants received {agent} or placebo for {rng.choice([4, 8, 12, 24])} "
                        f"weeks. The primary endpoint was {outcome}, measured at baseline and "
                        f"at study end. Analysis used a mixed-effects model."
                    ),
                    results=(
                        f"{finding} (p = 0.0{rng.randint(1, 4)}). The effect was consistent across "
                        f"prespecified subgroups. No change was observed in secondary endpoints. "
                        f"Adverse events were reported by {rng.randint(2, 9)}% of participants."
                    ),
                    discussion=(
                        f"Our data indicate that {agent} {verb} {outcome}. The magnitude of "
                        f"{pct}% is comparable with earlier synthetic reports. Limitations "
                        f"include the short follow-up and the single-centre design."
                    ),
                ),
            )
        )
    return docs


def write(dest: Path, n: int = 60, seed: int = SEED) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for pmcid, xml in generate(n, seed):
        p = dest / f"{pmcid}.xml"
        p.write_text(xml, encoding="utf-8")
        out.append(p)
    return out
