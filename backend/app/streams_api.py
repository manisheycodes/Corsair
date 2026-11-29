"""HTTP surface for Day 4 stream replay and bounded refinement."""
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from . import exp_store, stream_store
from .data_sources import _read
from .refinement import refine
from .stream_schema import RefineBudget, RefineReport, StreamReport, StreamScenario
from .streams import PRESETS, run_stream

router = APIRouter(prefix="/streams", tags=["Streams and refinement"])


class RefineRequest(BaseModel):
    dataset_id: str
    task_type: str = Field(pattern="^(classification|regression)$")
    target: str
    metric: str | None = None
    seed: int = 42
    budget: RefineBudget = Field(default_factory=RefineBudget)


class StreamRunRequest(BaseModel):
    experiment_id: str | None = None
    refine_id: str | None = None
    target: str
    task_type: str = Field(pattern="^(classification|regression)$")
    scenario_name: str | None = None
    scenario: StreamScenario | None = None
    seed: int = 42


@router.post("/refine", response_model=RefineReport)
def run_refine(payload: RefineRequest):
    if exp_store.get_dataset(payload.dataset_id) is None:
        raise HTTPException(404, "Dataset not found")
    report = refine(payload.dataset_id, payload.task_type, payload.target,
                    metric=payload.metric, budget=payload.budget, seed=payload.seed)
    stream_store.save_refinement(report)
    return report


@router.get("/refine")
def refinements(limit: int = Query(default=20, ge=1, le=100)):
    return stream_store.list_refinements(limit)


@router.get("/refine/{rid}", response_model=RefineReport)
def refinement(rid: str):
    rec = stream_store.get_refinement(rid)
    if rec is None:
        raise HTTPException(404, "Refinement not found")
    return rec


@router.post("/run", response_model=StreamReport)
def run(payload: StreamRunRequest):
    if bool(payload.experiment_id) == bool(payload.refine_id):
        raise HTTPException(400, "Provide exactly one of experiment_id or refine_id")
    scenario = payload.scenario or PRESETS.get(payload.scenario_name or "clean")
    if scenario is None:
        raise HTTPException(404, f"Unknown scenario: {payload.scenario_name}")

    if payload.refine_id:
        rep = stream_store.get_refinement(payload.refine_id)
        if rep is None:
            raise HTTPException(404, "Refinement not found")
        exp = exp_store.get_experiment(rep.get("best_experiment_id") or "")
        if exp is None or not exp.get("artifact_path"):
            raise HTTPException(400, "Refinement has no best trained model to stream")
        frame = _read(Path(rep["eval_path"]))
        artifact, source, held_out = exp["artifact_path"], f"refinement-eval:{payload.refine_id}", True
    else:
        exp = exp_store.get_experiment(payload.experiment_id)
        if exp is None:
            raise HTTPException(404, "Experiment not found")
        if not exp.get("artifact_path"):
            raise HTTPException(400, "Experiment has no trained model to stream")
        ds = exp_store.get_dataset(exp["dataset_id"])
        frame = _read(Path(ds["stored_path"]))
        artifact, source, held_out = exp["artifact_path"], f"experiment:{payload.experiment_id}", False

    report = run_stream(artifact, frame, payload.target, payload.task_type, scenario,
                        source=source, held_out=held_out, seed=payload.seed)
    stream_store.save_stream(report)
    return report


@router.get("")
def streams(limit: int = Query(default=20, ge=1, le=100)):
    return stream_store.list_streams(limit)


@router.get("/{sid}", response_model=StreamReport)
def stream(sid: str):
    rec = stream_store.get_stream(sid)
    if rec is None:
        raise HTTPException(404, "Stream report not found")
    return rec
