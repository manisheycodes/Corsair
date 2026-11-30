"""Evidence-backed experiment planner.

Combines the analysis and the research findings into a plan whose candidate
tasks and model choices are each tied to retrieved evidence where it exists, and
clearly marked as assumptions where it does not. Works with no dataset: it still
produces compatible candidate tasks, cited model options, a documented data
strategy, assumptions, and explicit unknowns.
"""
from __future__ import annotations

from . import providers
from .agent_schema import (Assumption, Citation, CandidateTask, DataStrategy,
                           ExperimentPlan, ModelOption, ProblemAnalysis, ResearchFindings)
from .research_store import get_case


def _rationale(analysis: ProblemAnalysis, models: list[ModelOption]) -> str:
    """One short LLM paragraph on the recommended approach; empty when no LLM."""
    if not providers.llm_ready():
        return ""
    try:
        picks = "; ".join(f"{m.task_type}: {', '.join(m.models)} ({m.evidence_strength})" for m in models)
        user = (f"Goal: {analysis.goal}\nCandidate tasks and model options: {picks}\n"
                "In 2-3 sentences, recommend which task and models to try first and why. Plain text only.")
        return providers.llm_complete(
            "You are a concise ML advisor. Recommend an approach grounded in the given options.",
            user, max_tokens=250)
    except Exception:
        return ""

# Conservative fallbacks when no retrieved case supports a task. Short names,
# aligned with the training-side candidates already used elsewhere.
DEFAULTS = {
    "classification": ["logistic_regression", "random_forest", "gradient_boosting"],
    "regression": ["ridge", "random_forest", "gradient_boosting"],
    "clustering": ["kmeans", "agglomerative", "dbscan"],
    "forecasting": ["seasonal_naive", "gradient_boosting"],
}


def _cases_by_task(case_ids: list[str]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for cid in case_ids:
        case = get_case(cid)
        if case:
            grouped.setdefault(case["task_type"], []).append(case)
    return grouped


def plan(analysis: ProblemAnalysis, findings: ResearchFindings) -> ExperimentPlan:
    grouped = _cases_by_task(findings.retrieved_case_ids)

    tasks: list[CandidateTask] = []
    models: list[ModelOption] = []
    extra_assumptions: list[Assumption] = []

    for cand in analysis.candidate_tasks:
        cases = grouped.get(cand.task_type, [])
        cites = [Citation(case_id=c["id"], title=c["title"], source_url=c["source_url"],
                          locator=c["evidence"][0]["locator"] if c.get("evidence") else "retrieval",
                          note="model evidence") for c in cases]
        tasks.append(CandidateTask(task_type=cand.task_type, rationale=cand.rationale,
                                   score=cand.score, citations=cites))
        if cases:
            names = sorted({m for c in cases for m in c["models"]})
            models.append(ModelOption(task_type=cand.task_type, models=names,
                                      evidence_strength="cited", citations=cites))
        else:
            models.append(ModelOption(task_type=cand.task_type,
                                      models=DEFAULTS.get(cand.task_type, []),
                                      evidence_strength="assumed"))
            extra_assumptions.append(Assumption(
                text=f"No retrieved case supports {cand.task_type}; its model list is a conservative default, not field evidence.",
                basis="inferred"))

    # Data strategy. With no dataset, all three paths are documented so Day 3 can
    # act on whichever the user chooses; isolation/compute bounds land in Day 3.
    if analysis.has_dataset:
        data_strategy = [DataStrategy(kind="uploaded", detail="Profile the uploaded dataset, then train on it.")]
    else:
        data_strategy = [
            DataStrategy(kind="uploaded", detail="Await a user upload matching the required fields."),
            DataStrategy(kind="referenced", detail="Search for a public dataset whose features match the situation; retain its source and license.",
                         citations=[c for c in findings.evidence][:3]),
            DataStrategy(kind="synthetic", detail="Generate a documented synthetic environment with recorded assumptions when no real data fits."),
        ]

    assumptions = list(analysis.assumptions) + extra_assumptions
    citations = {c.case_id: c for c in findings.evidence}
    for m in models:
        for c in m.citations:
            citations.setdefault(c.case_id, c)

    return ExperimentPlan(
        situation=analysis.situation,
        goal=analysis.goal,
        rationale=_rationale(analysis, models),
        candidate_tasks=tasks,
        model_options=models,
        data_strategy=data_strategy,
        assumptions=assumptions,
        unknowns=analysis.unknowns,
        citations=list(citations.values()),
    )
