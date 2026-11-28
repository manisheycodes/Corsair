"""Problem analyst.

Turns a free-text situation (with or without a dataset) into a structured
reading: the goal, compatible candidate tasks, assumptions, and explicit
unknowns. Deterministic and offline, so the same situation always reads the
same way. Evidence/citations are attached later by the researcher and planner.
"""
from __future__ import annotations

import re

from .agent_schema import Assumption, CandidateTask, ProblemAnalysis
from .research_retrieval import tokens

# Word cues per task. Kept small and readable on purpose; the analyst proposes
# compatible candidates, it does not try to be a final classifier.
CUES = {
    "classification": {
        "classify", "classification", "churn", "fraud", "default", "spam",
        "approve", "reject", "risk", "diagnose", "label", "category",
        "detect", "flag", "qualify",
    },
    "regression": {
        "predict", "estimate", "price", "revenue", "sales", "amount", "cost",
        "demand", "value", "duration", "temperature", "score", "how much",
    },
    "clustering": {
        "segment", "segmentation", "cluster", "group", "similar", "persona",
        "unsupervised", "profiles",
    },
    "forecasting": {
        "forecast", "future", "trend", "seasonal", "daily", "weekly",
        "monthly", "over time", "time series", "next",
    },
}

RATIONALE = {
    "classification": "The situation points to sorting records into discrete categories.",
    "regression": "The situation points to estimating a numeric quantity.",
    "clustering": "The situation points to grouping records with no labelled outcome.",
    "forecasting": "The situation mentions time or future values, so a time-aware task may apply.",
}


def _score(text: str, cues: set[str]) -> int:
    return sum(1 for cue in cues if cue in text)


def _extract_target(text: str) -> str | None:
    hit = re.search(
        r"(?:target|outcome|label)\s*(?:column|is|as|=|:)\s*[`\"']?([A-Za-z][A-Za-z0-9_]{0,63})",
        text,
        re.I,
    )
    return hit.group(1) if hit else None


def analyze_problem(situation: str, has_dataset: bool = False) -> ProblemAnalysis:
    text = situation.lower()
    goal = re.split(r"(?<=[.!?])\s+", situation.strip())[0][:300] or situation.strip()[:300]

    scored = [(name, _score(text, cues)) for name, cues in CUES.items()]
    hits = sorted([item for item in scored if item[1] > 0], key=lambda i: (-i[1], i[0]))

    if hits:
        tasks = [
            CandidateTask(task_type=name, rationale=RATIONALE[name], score=score)
            for name, score in hits
        ]
    else:
        # Nothing matched: keep the three broad supervised/unsupervised options
        # open rather than guessing one, and record the ambiguity as an unknown.
        tasks = [
            CandidateTask(task_type=name, rationale="No strong task cue found; kept as a broad option.", score=0)
            for name in ("classification", "regression", "clustering")
        ]

    target = _extract_target(situation)

    assumptions: list[Assumption] = [
        Assumption(text="Only tabular data is handled by the current system.", basis="default"),
    ]
    if has_dataset:
        assumptions.append(Assumption(text="A dataset is available and will be profiled before training.", basis="stated"))
    else:
        assumptions.append(Assumption(
            text="No dataset is available yet; the plan must source data by upload, reference, or documented synthesis.",
            basis="stated",
        ))

    unknowns: list[str] = []
    supervised = any(t.task_type in {"classification", "regression", "forecasting"} for t in tasks)
    if supervised and not target:
        unknowns.append("Which historical outcome column should the model learn to predict?")
    unknowns.append("Which fields are available before the prediction is needed?")
    if not has_dataset:
        unknowns.append("Where will the training data come from (upload, public reference, or synthetic)?")
    if not hits:
        unknowns.append("Should the outcome be a category, a numeric value, or an unlabelled grouping?")

    return ProblemAnalysis(
        situation=situation.strip(),
        goal=goal,
        has_dataset=has_dataset,
        keywords=sorted(tokens(situation))[:20],
        candidate_tasks=tasks,
        assumptions=assumptions,
        unknowns=unknowns,
    )
