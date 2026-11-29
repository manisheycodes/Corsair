"""Day 2 coordinator: analyze -> research -> plan -> persist.

Framework-free so the whole flow is testable without the web layer.
"""
from __future__ import annotations

from . import agent_store, db
from .agent_schema import Investigation, InvestigationRequest
from .analysis import analyze_problem
from .planner import plan
from .researcher import investigate


def run_investigation(req: InvestigationRequest, discover_fn=None) -> Investigation:
    analysis = analyze_problem(req.situation, req.has_dataset)
    findings = investigate(req.situation, analysis, allow_online=req.allow_online, discover_fn=discover_fn)
    experiment_plan = plan(analysis, findings)
    created = db.now()
    record = Investigation(
        id=agent_store.new_id(req.situation, created),
        created_at=created,
        analysis=analysis,
        findings=findings,
        plan=experiment_plan,
    )
    agent_store.save(record)
    return record
