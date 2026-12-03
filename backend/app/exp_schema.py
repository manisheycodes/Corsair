"""Day 3 contracts: datasets with provenance, and reproducible experiments."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskName = Literal["classification", "regression", "clustering"]
Modality = Literal["ml", "dl", "codegen"]


class Provenance(BaseModel):
    source: str
    license: str = "unspecified"
    accessibility: str = "local"


class DatasetRecord(BaseModel):
    id: str
    kind: Literal["uploaded", "referenced", "synthetic"]
    filename: str
    stored_path: str = ""           # empty when a reference was not downloaded
    data_version: str               # content hash — same bytes, same version
    rows: int | None = None
    cols: int | None = None
    provenance: Provenance
    assumptions: list[str] = Field(default_factory=list)
    seed: int | None = None         # set for synthetic data
    target: str = ""                # label column of synthetic data; empty when unsupervised
    schema_source: str = ""         # who shaped synthetic data: "llm" or "default"
    created_at: str = ""


class Budget(BaseModel):
    timeout_s: int = Field(default=60, ge=1, le=1800)
    max_rows: int = Field(default=20000, ge=30)


class ExperimentSpec(BaseModel):
    dataset_id: str
    task_type: TaskName
    target: str | None = None
    metric: str | None = None
    modality: Modality = "ml"
    seed: int = 42
    budget: Budget = Field(default_factory=Budget)
    models: list[str] | None = None     # limit the search to these algorithms
    wide: bool = False                  # search a broader parameter grid


class ExperimentRecord(BaseModel):
    id: str
    investigation_id: str | None = None
    dataset_id: str
    data_version: str
    task_type: TaskName
    modality: Modality
    seed: int
    budget: Budget
    status: Literal["running", "completed", "failed", "skipped"]
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_path: str | None = None
    logs: list[str] = Field(default_factory=list)
    reason: str | None = None
    created_at: str
    finished_at: str | None = None
