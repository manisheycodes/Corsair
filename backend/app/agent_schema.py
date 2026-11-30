"""Structured contracts for the Day 2 analysis, research, and planning agents.

Every agent takes and returns an explicit model so decisions, evidence, and
assumptions stay inspectable instead of hiding inside free text.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskName = Literal["classification", "regression", "clustering", "forecasting"]


class Citation(BaseModel):
    """A pointer back to a stored case and the evidence inside it."""

    case_id: str
    title: str
    source_url: str
    locator: str = "retrieval"
    note: str = ""


class Assumption(BaseModel):
    text: str
    basis: Literal["stated", "inferred", "default"] = "inferred"


class CandidateTask(BaseModel):
    task_type: TaskName
    rationale: str
    score: int = 0
    citations: list[Citation] = Field(default_factory=list)


class ProblemAnalysis(BaseModel):
    situation: str
    goal: str
    has_dataset: bool
    keywords: list[str] = Field(default_factory=list)
    candidate_tasks: list[CandidateTask] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    mode: str = "heuristic"      # "llm" when an LLM did the analysis, else "heuristic"


class Decision(BaseModel):
    step: str
    detail: str


class ModelOption(BaseModel):
    task_type: TaskName
    models: list[str]
    evidence_strength: Literal["cited", "assumed"]
    citations: list[Citation] = Field(default_factory=list)


class ResearchFindings(BaseModel):
    situation: str
    summary: str = ""            # LLM RAG synthesis over retrieved cases + web results
    retrieved_case_ids: list[str] = Field(default_factory=list)
    evidence: list[Citation] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    discovery_attempted: bool = False
    discovery: dict[str, Any] = Field(default_factory=dict)
    decisions: list[Decision] = Field(default_factory=list)


class DataStrategy(BaseModel):
    kind: Literal["uploaded", "referenced", "synthetic"]
    detail: str
    citations: list[Citation] = Field(default_factory=list)


class ExperimentPlan(BaseModel):
    situation: str
    goal: str
    rationale: str = ""          # LLM-written reasoning when available
    candidate_tasks: list[CandidateTask] = Field(default_factory=list)
    model_options: list[ModelOption] = Field(default_factory=list)
    data_strategy: list[DataStrategy] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class InvestigationRequest(BaseModel):
    situation: str = Field(min_length=10, max_length=4000)
    has_dataset: bool = False
    allow_online: bool = False


class Investigation(BaseModel):
    id: str
    created_at: str
    analysis: ProblemAnalysis
    findings: ResearchFindings
    plan: ExperimentPlan
