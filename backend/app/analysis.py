"""Problem analyst.

Turns a free-text situation (with or without a dataset) into a structured
reading: the goal, compatible candidate tasks, assumptions, and explicit
unknowns. When an LLM is configured it does the reading — so a vague or
non-ML situation is understood and flagged rather than echoed back. Without a
key it falls back to a deterministic keyword heuristic so the app still works
offline. Evidence/citations are attached later by the researcher and planner.
"""
from __future__ import annotations

import json
import re

from . import providers
from .agent_schema import Assumption, CandidateTask, ProblemAnalysis
from .research_retrieval import tokens

VALID_TASKS = {"classification", "regression", "clustering", "forecasting"}

# Word cues for the offline fallback only.
CUES = {
    "classification": {"classify", "classification", "churn", "fraud", "default", "spam",
                       "approve", "reject", "risk", "diagnose", "label", "category",
                       "detect", "flag", "qualify"},
    "regression": {"predict", "estimate", "price", "revenue", "sales", "amount", "cost",
                   "demand", "value", "duration", "temperature", "score", "how much"},
    "clustering": {"segment", "segmentation", "cluster", "group", "similar", "persona",
                   "unsupervised", "profiles"},
    "forecasting": {"forecast", "future", "trend", "seasonal", "daily", "weekly",
                    "monthly", "over time", "time series", "next"},
}

RATIONALE = {
    "classification": "The situation points to sorting records into discrete categories.",
    "regression": "The situation points to estimating a numeric quantity.",
    "clustering": "The situation points to grouping records with no labelled outcome.",
    "forecasting": "The situation mentions time or future values, so a time-aware task may apply.",
}


def analyze_problem(situation: str, has_dataset: bool = False) -> ProblemAnalysis:
    if providers.llm_ready():
        try:
            return _llm_analyze(situation, has_dataset)
        except Exception:
            pass                         # any LLM/parse failure -> deterministic fallback
    return _heuristic_analyze(situation, has_dataset)


# ---------------- LLM path ----------------

SYSTEM = (
    "You are a precise ML problem analyst. Given a short situation, decide whether it describes a "
    "machine-learning task and, if so, which. If the situation names something to predict, detect, "
    "classify, diagnose, estimate, forecast, score, or group — even indirectly, such as 'a dataset for "
    "predicting X' or 'modelling Y' — treat it as an ML task and name the task type(s). Only set "
    "is_ml_problem=false when there is genuinely no predictive or grouping goal at all. "
    "Respond with ONLY a JSON object, no prose, no code fences, with keys: is_ml_problem (bool), "
    "goal (one clear sentence restating the modelling goal, or why it is not an ML task), candidate_tasks "
    "(array of objects {task_type, rationale}; task_type is one of classification, regression, clustering, "
    "forecasting; empty only if not an ML task), assumptions (array of short strings), unknowns (array of "
    "short questions that must be answered before modelling)."
)


def _json(raw: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    text = fenced.group(1) if fenced else raw
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in LLM reply")
    return json.loads(text[start:end + 1])


def _llm_analyze(situation: str, has_dataset: bool) -> ProblemAnalysis:
    user = (f"Situation: {situation}\n"
            f"The user {'has' if has_dataset else 'does not yet have'} a dataset.\n"
            "Return the JSON object now.")
    data = _json(providers.llm_complete(SYSTEM, user, max_tokens=900))

    tasks = [CandidateTask(task_type=t["task_type"], rationale=t.get("rationale", ""), score=1)
             for t in data.get("candidate_tasks", [])
             if isinstance(t, dict) and t.get("task_type") in VALID_TASKS]

    assumptions = [Assumption(text=str(a), basis="inferred") for a in data.get("assumptions", []) if str(a).strip()]
    assumptions.append(Assumption(text="Only tabular data is handled by the current system.", basis="default"))
    if has_dataset:
        assumptions.append(Assumption(text="A dataset is available and will be profiled before training.", basis="stated"))
    else:
        assumptions.append(Assumption(
            text="No dataset is available yet; the plan must source data by upload, reference, or documented synthesis.",
            basis="stated"))

    unknowns = [str(u) for u in data.get("unknowns", []) if str(u).strip()]
    if not data.get("is_ml_problem", True):
        unknowns = ["This situation does not clearly describe a prediction or grouping task — restate it as one before modelling."] + unknowns

    goal = str(data.get("goal") or situation).strip()[:300]
    return ProblemAnalysis(
        situation=situation.strip(), goal=goal, has_dataset=has_dataset,
        keywords=sorted(tokens(situation))[:20], candidate_tasks=tasks,
        assumptions=assumptions, unknowns=unknowns or ["Which fields are available before the prediction is needed?"],
        mode="llm",
    )


# ---------------- deterministic fallback ----------------

def _score(text: str, cues: set[str]) -> int:
    return sum(1 for cue in cues if cue in text)


def _extract_target(text: str) -> str | None:
    hit = re.search(r"(?:target|outcome|label)\s*(?:column|is|as|=|:)\s*[`\"']?([A-Za-z][A-Za-z0-9_]{0,63})", text, re.I)
    return hit.group(1) if hit else None


def _heuristic_analyze(situation: str, has_dataset: bool) -> ProblemAnalysis:
    text = situation.lower()
    goal = re.split(r"(?<=[.!?])\s+", situation.strip())[0][:300] or situation.strip()[:300]

    scored = [(name, _score(text, cues)) for name, cues in CUES.items()]
    hits = sorted([i for i in scored if i[1] > 0], key=lambda i: (-i[1], i[0]))
    if hits:
        tasks = [CandidateTask(task_type=n, rationale=RATIONALE[n], score=s) for n, s in hits]
    else:
        tasks = [CandidateTask(task_type=n, rationale="No strong task cue found; kept as a broad option.", score=0)
                 for n in ("classification", "regression", "clustering")]

    target = _extract_target(situation)
    assumptions = [Assumption(text="Only tabular data is handled by the current system.", basis="default")]
    if has_dataset:
        assumptions.append(Assumption(text="A dataset is available and will be profiled before training.", basis="stated"))
    else:
        assumptions.append(Assumption(
            text="No dataset is available yet; the plan must source data by upload, reference, or documented synthesis.",
            basis="stated"))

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
        situation=situation.strip(), goal=goal, has_dataset=has_dataset,
        keywords=sorted(tokens(situation))[:20], candidate_tasks=tasks,
        assumptions=assumptions, unknowns=unknowns, mode="heuristic",
    )
