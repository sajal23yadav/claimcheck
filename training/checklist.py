"""Pairs written by hand to catch the mistakes a benchmark average hides.

The first model scored 79% on HealthVer and still told people hydroxychloroquine prevents COVID
deaths, because it judged familiar claims without reading the sentence. Every claim here appears
with several sentences, so an answer that ignores the sentence cannot pass. Never used for training.
"""

from __future__ import annotations

S, R, N = 0, 1, 2  # support, refute, neutral

CASES: dict[str, list[tuple[str, int]]] = {
    "Hydroxychloroquine reduces deaths from COVID-19": [
        (
            "Mortality was significantly lower in COVID-19 patients who received hydroxychloroquine.",
            S,
        ),
        (
            "Hydroxychloroquine makes little or no difference to death from any cause in COVID-19.",
            R,
        ),
        (
            "In hospitalised COVID-19 patients, hydroxychloroquine did not reduce 28-day mortality.",
            R,
        ),
        (
            "Several drugs have been tested for the treatment of COVID-19, including hydroxychloroquine.",
            N,
        ),
        ("Doctors have been prescribing hydroxychloroquine as a treatment for COVID-19.", N),
        (
            "Trials are under way to find out whether hydroxychloroquine lowers COVID-19 mortality.",
            N,
        ),
    ],
    "Ivermectin speeds up recovery from COVID-19": [
        (
            "Patients given ivermectin recovered from COVID-19 two days sooner than those given placebo.",
            S,
        ),
        ("Ivermectin did not shorten the time to recovery in outpatients with COVID-19.", R),
        ("Ivermectin is an antiparasitic drug that has been repurposed for COVID-19.", N),
    ],
    "Vitamin C prevents the common cold": [
        (
            "Adults who took vitamin C daily caught significantly fewer colds than the placebo group.",
            S,
        ),
        ("Regular vitamin C supplementation had no effect on the incidence of the common cold.", R),
        ("Vitamin C has been studied as a remedy for the common cold for decades.", N),
    ],
    "Statins lower LDL cholesterol": [
        ("Statin therapy reduced LDL cholesterol by 38% compared with placebo.", S),
        ("LDL cholesterol did not change in patients treated with statins.", R),
        ("Statins are among the most widely prescribed medicines in the world.", N),
    ],
    "The MMR vaccine causes autism": [
        (
            "Children given the MMR vaccine had a higher rate of autism than unvaccinated children.",
            S,
        ),
        ("MMR vaccination was not associated with an increased risk of autism.", R),
        ("Some parents worry that the MMR vaccine is linked to autism.", N),
    ],
    "Smoking increases the risk of lung cancer": [
        ("Current smokers had a twentyfold higher risk of lung cancer than never smokers.", S),
        ("Smoking was not associated with lung cancer risk in this cohort.", R),
        ("Smoking history was recorded for all patients with lung cancer.", N),
    ],
    "Metformin lowers blood glucose in type 2 diabetes": [
        (
            "Metformin significantly reduced fasting glucose in type 2 diabetes compared with placebo.",
            S,
        ),
        ("In patients with type 2 diabetes, metformin raised fasting glucose.", R),
        ("Metformin is widely prescribed for type 2 diabetes.", N),
    ],
    "Vitamin D supplements reduce fractures in older adults": [
        (
            "Older adults taking vitamin D had significantly fewer fractures than those on placebo.",
            S,
        ),
        ("Vitamin D supplementation did not lower the rate of fractures in older adults.", R),
        ("We measured vitamin D levels in older adults with a recent fracture.", N),
    ],
    "Coffee consumption raises blood pressure": [
        ("Blood pressure rose significantly after coffee intake.", S),
        ("Coffee drinkers had lower blood pressure than people who did not drink coffee.", R),
        (
            "Participants reported their daily coffee consumption and had their blood pressure taken.",
            N,
        ),
    ],
}

PAIRS = [(claim, sentence, y) for claim, rows in CASES.items() for sentence, y in rows]
