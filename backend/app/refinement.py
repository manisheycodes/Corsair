"""Bounded refinement.

Reserves an untouched evaluation split, then tries a small, declared set of
strategies — training each candidate in isolation and scoring it on the reserved
eval data with the declared metric. Every attempt is recorded, successes and
failures alike. The loop stops on the first of: attempt cap, time budget, or no
improvement for `patience` attempts.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from . import db, dl, exp_store
from .config import UPLOAD_DIR
from .data_sources import _new_id, _read, _version_bytes
from .evaluation import better, default_metric, score_artifact, split_frame
from .exp_schema import Budget, DatasetRecord, ExperimentSpec, Provenance
from .experiments import run_experiment
from .stream_schema import RefineAttempt, RefineBudget, RefineReport


def _write_split(frame, tag: str, base_id: str, out_dir: Path | None = None):
    out_dir = out_dir or UPLOAD_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{tag}-{base_id}.csv"
    frame.to_csv(dest, index=False)
    return dest, _version_bytes(dest)


def _strategies(task_type: str) -> list[tuple[str, str, int]]:
    plan = [("ml_baseline", "ml", 120)]
    if task_type in dl.SUPPORTED_TASKS:
        plan.append(("dl_mlp", "dl", 180))
    plan.append(("ml_rerun", "ml", 120))
    return plan


def refine(dataset_id: str, task_type: str, target: str, metric: str | None = None,
           budget: RefineBudget | None = None, seed: int = 42, executor=None, score_fn=None) -> RefineReport:
    base = exp_store.get_dataset(dataset_id)
    if base is None:
        raise ValueError(f"Unknown dataset: {dataset_id}")
    if task_type not in {"classification", "regression"}:
        raise ValueError("Refinement needs a supervised task with labels")

    budget = budget or RefineBudget()
    metric = metric or default_metric(task_type)
    frame = _read(Path(base["stored_path"]))
    train_df, eval_df = split_frame(frame, seed)
    train_path, train_ver = _write_split(train_df, "train", dataset_id)
    eval_path, eval_ver = _write_split(eval_df, "eval", dataset_id)

    train_ds = DatasetRecord(
        id=_new_id("derived", train_ver), kind=base["kind"], filename=train_path.name,
        stored_path=str(train_path), data_version=train_ver, rows=len(train_df), cols=train_df.shape[1],
        provenance=Provenance(source=f"train split of {dataset_id}",
                              license=base["provenance"]["license"], accessibility="derived split"),
        seed=seed, created_at=db.now(),
    )
    exp_store.save_dataset(train_ds)

    def score(artifact) -> tuple[str, float]:
        if score_fn is not None:
            return score_fn(artifact)
        return score_artifact(artifact, eval_df, target, task_type, metric)

    attempts: list[RefineAttempt] = []
    best_val = best_i = best_exp = None
    misses = 0
    stop = "strategies_exhausted"
    started = time.time()

    for i, (name, modality, timeout) in enumerate(_strategies(task_type)):
        if i >= budget.max_attempts:
            stop = "max_attempts"
            break
        if time.time() - started > budget.time_s:
            stop = "time_budget"
            break
        if modality == "dl" and not dl.supported():
            attempts.append(RefineAttempt(index=i, strategy=name, modality=modality, status="failed",
                                          reason="deep-learning modality unavailable", kept=False))
            continue

        spec = ExperimentSpec(dataset_id=train_ds.id, task_type=task_type, target=target,
                              modality=modality, seed=seed, budget=Budget(timeout_s=timeout))
        rec = run_experiment(spec, executor=executor)
        if rec.status != "completed" or not rec.artifact_path:
            attempts.append(RefineAttempt(index=i, strategy=name, modality=modality, status="failed",
                                          reason=rec.reason or "no artifact produced",
                                          experiment_id=rec.id, kept=False))
            continue

        mname, val = score(rec.artifact_path)
        improved = best_val is None or better(val, best_val, mname)
        attempts.append(RefineAttempt(index=i, strategy=name, modality=modality, status="completed",
                                      metric_name=mname, metric_value=round(val, 4), kept=improved,
                                      experiment_id=rec.id))
        if improved:
            best_val, best_i, best_exp = val, i, rec.id
            misses = 0
        else:
            misses += 1
            if misses >= budget.patience:
                stop = "no_improvement"
                break

    return RefineReport(
        id=hashlib.sha256(f"{dataset_id}|{db.now()}".encode()).hexdigest()[:16],
        dataset_id=dataset_id, task_type=task_type, metric_name=metric, attempts=attempts,
        best_attempt=best_i, best_metric=round(best_val, 4) if best_val is not None else None,
        best_experiment_id=best_exp, stop_reason=stop, train_version=train_ver,
        eval_version=eval_ver, eval_path=str(eval_path), created_at=db.now(),
    )
