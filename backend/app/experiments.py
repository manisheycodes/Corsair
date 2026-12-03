"""Isolated, reproducible experiment runner.

Each run trains one candidate in its own subprocess with a wall-clock budget,
and records the data version, seed, budget, status, metrics and failure logs so
the result can be reproduced or diagnosed. The ML path reuses the existing
trainer; the DL path is the supported MLP modality and is capability-gated.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from . import agent_store, db, dl, exp_store
from .config import ARTIFACT_DIR, BASE_DIR
from .data_sources import make_synthetic
from .exp_schema import Budget, ExperimentRecord, ExperimentSpec

EXECUTABLE_TASKS = {"classification", "regression", "clustering"}


def subprocess_execute(job: dict, timeout_s: int) -> tuple[bool, dict | None, list[str]]:
    """Run one training job in isolation. Returns (ok, result, logs)."""
    with tempfile.TemporaryDirectory() as tmp:
        job_file = Path(tmp) / "job.json"
        out_file = Path(tmp) / "out.json"
        job_file.write_text(json.dumps(job))
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "app.run_train", str(job_file), str(out_file)],
                capture_output=True, text=True, timeout=timeout_s, cwd=str(BASE_DIR),
            )
        except subprocess.TimeoutExpired as exc:
            return False, None, [f"timed out after {timeout_s}s (compute budget)",
                                 "stderr: " + (exc.stderr or "")[-1500:]]
        logs: list[str] = []
        if proc.stdout.strip():
            logs.append("stdout: " + proc.stdout[-1500:])
        if proc.stderr.strip():
            logs.append("stderr: " + proc.stderr[-1500:])
        if proc.returncode != 0 or not out_file.exists():
            logs.append(f"exit code {proc.returncode}")
            return False, None, logs
        return True, json.loads(out_file.read_text()), logs


def _exp_id(dataset_id: str, created_at: str, seed: int) -> str:
    return hashlib.sha256(f"{dataset_id}|{created_at}|{seed}".encode()).hexdigest()[:20]


def run_experiment(spec: ExperimentSpec, investigation_id: str | None = None, executor=None) -> ExperimentRecord:
    ds = exp_store.get_dataset(spec.dataset_id)
    if ds is None:
        raise ValueError(f"Unknown dataset: {spec.dataset_id}")

    created = db.now()
    exp_id = _exp_id(spec.dataset_id, created, spec.seed)
    artifact = ARTIFACT_DIR / f"exp-{exp_id}.joblib"
    rec = ExperimentRecord(
        id=exp_id, investigation_id=investigation_id, dataset_id=spec.dataset_id,
        data_version=ds["data_version"], task_type=spec.task_type, modality=spec.modality,
        seed=spec.seed, budget=spec.budget, status="running", created_at=created,
    )
    exp_store.save_experiment(rec)

    def finish(status: str, **changes) -> ExperimentRecord:
        rec.status = status
        rec.finished_at = db.now()
        for key, value in changes.items():
            setattr(rec, key, value)
        exp_store.save_experiment(rec)
        return rec

    # Guards before spending any compute.
    if spec.modality == "dl" and not dl.supported():
        return finish("skipped", reason="Deep-learning modality is unavailable in this environment.",
                      logs=["scikit-learn neural_network backend not importable"])
    if spec.modality == "dl" and spec.task_type not in dl.SUPPORTED_TASKS:
        return finish("skipped", reason=f"Deep-learning modality does not support {spec.task_type}.")
    if not ds.get("stored_path"):
        return finish("skipped", reason="Referenced dataset was not downloaded; provide data before training.")

    job = {
        "modality": spec.modality, "path": ds["stored_path"], "target": spec.target,
        "task_type": spec.task_type, "metric": spec.metric, "artifact": str(artifact),
        "seed": spec.seed, "max_rows": spec.budget.max_rows, "models": spec.models, "wide": spec.wide,
    }
    ok, result, logs = (executor or subprocess_execute)(job, spec.budget.timeout_s)
    if ok:
        return finish("completed", metrics=result, logs=logs,
                      artifact_path=str(artifact) if artifact.exists() else None)
    return finish("failed", reason="Training did not complete within budget or raised an error.", logs=logs)


def _pick_task(plan: dict) -> str:
    for cand in plan.get("candidate_tasks", []):
        task = cand["task_type"]
        if task == "forecasting":
            return "regression"       # nearest executable modelling task
        if task in EXECUTABLE_TASKS:
            return task
    return "classification"


def run_from_investigation(inv_id: str, modality: str = "ml", seed: int = 42,
                           rows: int = 300, executor=None) -> ExperimentRecord:
    """Day 2 plan -> synthetic data -> isolated training. Closes the no-dataset loop."""
    inv = agent_store.get(inv_id)
    if inv is None:
        raise ValueError(f"Unknown investigation: {inv_id}")
    task = _pick_task(inv["plan"])
    from .calibrate import calibrate
    spec = calibrate(inv["analysis"]["situation"], task)
    task = spec.get("task_type", task)           # an agent design fixes the task it was drawn for
    ds = make_synthetic(task, seed=seed, rows=rows, feats=spec["n_features"], classes=spec["n_classes"],
                        noise=spec["noise"], names=spec["feature_names"],
                        note=spec["notes"] if spec.get("calibrated") else "",
                        target=spec.get("target_name", "target"), balance=spec.get("class_balance"),
                        columns=spec.get("columns"), source="llm" if spec.get("calibrated") else "default")
    exp_store.save_dataset(ds)
    spec = ExperimentSpec(
        dataset_id=ds.id, task_type=task, target=ds.target or None,
        modality=modality, seed=seed, budget=Budget(),
    )
    return run_experiment(spec, investigation_id=inv_id, executor=executor)
