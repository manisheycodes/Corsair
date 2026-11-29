"""HTTP surface for Day 3 data acquisition and experiments."""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from . import exp_store
from .data_sources import make_synthetic, register_referenced
from .experiments import run_experiment, run_from_investigation
from .exp_schema import DatasetRecord, ExperimentRecord, ExperimentSpec

router = APIRouter(prefix="/experiments", tags=["Experiments"])


class SyntheticRequest(BaseModel):
    task_type: str = Field(pattern="^(classification|regression|clustering)$")
    seed: int = 42
    rows: int = Field(default=300, ge=30, le=20000)


class CodegenRequest(BaseModel):
    dataset_id: str
    task_type: str = Field(pattern="^(classification|regression|clustering)$")
    target: str
    situation: str = Field(min_length=5, max_length=4000)
    seed: int = 42


class ReferencedRequest(BaseModel):
    url: str = Field(min_length=4, max_length=1000)
    license: str = "unspecified"


class FromInvestigationRequest(BaseModel):
    modality: str = Field(default="ml", pattern="^(ml|dl)$")
    seed: int = 42
    rows: int = Field(default=300, ge=30, le=20000)


@router.post("/datasets/synthetic", response_model=DatasetRecord)
def create_synthetic(payload: SyntheticRequest):
    record = make_synthetic(payload.task_type, seed=payload.seed, rows=payload.rows)
    exp_store.save_dataset(record)
    return record


@router.post("/datasets/referenced", response_model=DatasetRecord)
def create_referenced(payload: ReferencedRequest):
    record = register_referenced(payload.url, license=payload.license)
    exp_store.save_dataset(record)
    return record


@router.get("/datasets")
def datasets(limit: int = Query(default=20, ge=1, le=100)):
    return exp_store.list_datasets(limit)


@router.get("/datasets/{ds_id}", response_model=DatasetRecord)
def dataset(ds_id: str):
    record = exp_store.get_dataset(ds_id)
    if record is None:
        raise HTTPException(404, "Dataset not found")
    return record


@router.post("/run", response_model=ExperimentRecord)
def run(spec: ExperimentSpec):
    if exp_store.get_dataset(spec.dataset_id) is None:
        raise HTTPException(404, "Dataset not found")
    return run_experiment(spec)


@router.post("/from-investigation/{inv_id}", response_model=ExperimentRecord)
def from_investigation(inv_id: str, payload: FromInvestigationRequest):
    try:
        return run_from_investigation(inv_id, modality=payload.modality, seed=payload.seed, rows=payload.rows)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@router.post("/codegen-run", response_model=ExperimentRecord)
def codegen_run(payload: CodegenRequest):
    from .codegen import allowed, run_codegen
    if not allowed():
        raise HTTPException(403, "Code generation is disabled. Set an LLM key and AUTOBUILD_CODEGEN_ALLOW=true.")
    if exp_store.get_dataset(payload.dataset_id) is None:
        raise HTTPException(404, "Dataset not found")
    return run_codegen(payload.dataset_id, payload.task_type, payload.target, payload.situation, seed=payload.seed)


@router.get("/{exp_id}", response_model=ExperimentRecord)
def experiment(exp_id: str):
    record = exp_store.get_experiment(exp_id)
    if record is None:
        raise HTTPException(404, "Experiment not found")
    return record


@router.get("")
def experiments(limit: int = Query(default=20, ge=1, le=100)):
    return exp_store.list_experiments(limit)
