"""Day 4 contracts: stream scenarios, stream reports, and bounded refinement."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class StreamScenario(BaseModel):
    missingness: float = Field(default=0.0, ge=0.0, le=1.0)   # chance a feature cell is missing
    noise: float = Field(default=0.0, ge=0.0, le=5.0)         # gaussian noise scale (x feature std)
    label_delay: int = Field(default=0, ge=0, le=1000)        # steps before a label arrives
    drift: float = Field(default=0.0, ge=0.0, le=5.0)         # feature-mean drift across the stream


class StreamReport(BaseModel):
    id: str
    source: str                      # "experiment:<id>" or "refinement-eval:<id>"
    held_out: bool                   # was the streamed data withheld from training?
    task_type: str
    mode: str = "inference"          # stream inference, not online learning
    scenario: StreamScenario
    n_events: int
    n_scored: int
    n_pending_labels: int
    n_missing_cells: int
    n_failures: int
    metric_name: str | None = None
    metric_value: float | None = None
    windows: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    created_at: str


class RefineBudget(BaseModel):
    max_attempts: int = Field(default=3, ge=1, le=10)
    time_s: int = Field(default=600, ge=5, le=3600)
    patience: int = Field(default=2, ge=1, le=10)             # stop after this many non-improving attempts


class RefineAttempt(BaseModel):
    index: int
    strategy: str
    modality: str
    status: Literal["completed", "failed"]
    metric_name: str | None = None
    metric_value: float | None = None
    kept: bool = False
    experiment_id: str | None = None
    reason: str | None = None


class RefineReport(BaseModel):
    id: str
    dataset_id: str
    task_type: str
    metric_name: str
    attempts: list[RefineAttempt] = Field(default_factory=list)
    best_attempt: int | None = None
    best_metric: float | None = None
    best_experiment_id: str | None = None
    stop_reason: str
    train_version: str
    eval_version: str
    eval_path: str
    created_at: str
