"""HTTP surface for the autopilot. Runs execute in the background; clients poll."""
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import autopilot, exp_store

router = APIRouter(prefix="/autopilot", tags=["Autopilot"])


class StartRequest(BaseModel):
    agent_run_id: str
    rows: int = Field(default=300, ge=30, le=5000)
    batches: int = Field(default=3, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    scenario: str = Field(default="harsh", pattern="^(clean|noisy|delayed|drifting|harsh)$")
    algorithms: list[int] | None = None


@router.post("/start")
def start(payload: StartRequest):
    try:
        return autopilot.public(autopilot.start(**payload.model_dump()))
    except LookupError as exc:
        raise HTTPException(404, str(exc.args[0]))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


def _run_or_404(run_id: str, after: int = 0) -> dict:
    run = autopilot.get(run_id, after)
    if run is None:
        raise HTTPException(404, "Autopilot run not found")
    return run


@router.get("/{run_id}")
def status(run_id: str, after: int = Query(default=0, ge=0)):
    return autopilot.public(_run_or_404(run_id, after))


@router.post("/{run_id}/cancel")
def cancel(run_id: str):
    _run_or_404(run_id)
    return {"cancelling": autopilot.cancel(run_id)}


@router.get("/{run_id}/report")
def report(run_id: str):
    return {"markdown": _run_or_404(run_id)["markdown"]}


@router.get("/{run_id}/data/{key}/{part}")
def data(run_id: str, key: str, part: str):
    """Download one generated dataset. Paths come from stored records, never from the request."""
    item = next((a for a in _run_or_404(run_id)["algorithms"] if a["key"] == key), None)
    entry = (item or {}).get("data", {}).get(part) if part in {"train", "validation", "test"} else None
    ds = exp_store.get_dataset(entry["dataset_id"]) if entry else None
    if ds is None or not Path(ds["stored_path"]).exists():
        raise HTTPException(404, "Dataset not found")
    return FileResponse(ds["stored_path"], media_type="text/csv", filename=f"{key}-{part}.csv")
