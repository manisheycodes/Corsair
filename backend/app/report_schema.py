"""Day 5 contracts: a cited, exportable report assembled from stored work."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ReportSection(BaseModel):
    title: str
    body: str = ""
    items: list[dict[str, Any]] = Field(default_factory=list)


class ReportBundle(BaseModel):
    id: str
    created_at: str
    title: str
    situation: str | None = None
    investigation_id: str | None = None
    experiment_id: str | None = None
    refine_id: str | None = None
    stream_id: str | None = None
    autopilot_id: str | None = None
    sections: list[ReportSection] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    markdown: str = ""


class ReportRequest(BaseModel):
    investigation_id: str | None = None
    experiment_id: str | None = None
    refine_id: str | None = None
    stream_id: str | None = None
    autopilot_id: str | None = None
