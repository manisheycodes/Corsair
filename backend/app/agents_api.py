"""HTTP surface for the Day 2 agents. Thin wrapper over the framework-free flow."""
from fastapi import APIRouter, HTTPException, Query

from .agent_schema import Investigation, InvestigationRequest, ProblemAnalysis
from .agents import run_investigation
from .analysis import analyze_problem
from .agent_store import get as get_investigation, list_recent

router = APIRouter(prefix="/research", tags=["Research agents"])


@router.post("/analyze", response_model=ProblemAnalysis)
def analyze(payload: InvestigationRequest):
    return analyze_problem(payload.situation, payload.has_dataset)


@router.post("/investigate", response_model=Investigation)
def investigate(payload: InvestigationRequest):
    return run_investigation(payload)


@router.get("/investigations")
def investigations(limit: int = Query(default=20, ge=1, le=100)):
    return list_recent(limit)


@router.get("/investigations/{inv_id}", response_model=Investigation)
def investigation(inv_id: str):
    record = get_investigation(inv_id)
    if record is None:
        raise HTTPException(404, "Investigation not found")
    return record
