"""Agentic coding: an LLM writes a full, self-contained experiment script.

The generated script is executed in its own subprocess with a wall-clock budget
and a temporary working directory, reusing the Day 3 isolation pattern. Running
generated code is gated behind AUTOBUILD_CODEGEN_ALLOW because it executes with
the server's privileges — keep it to a trusted local machine and never expose
this endpoint publicly. The exact script that ran is kept in the run logs.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config, db, exp_store, providers
from .config import ARTIFACT_DIR
from .data_sources import _read
from .exp_schema import Budget, ExperimentRecord

SYSTEM = (
    "You are a careful ML engineer. Output ONE self-contained Python 3 script and nothing else. "
    "The script must: read a CSV whose path is sys.argv[1]; train a model for the stated task using "
    "only pandas, numpy and scikit-learn; never access the network; write nothing except the joblib "
    "artifact saved to sys.argv[2]; and print exactly one JSON line to stdout with keys "
    "best_model (str), leaderboard (list of objects with model, metric, score) and notes (str). "
    "No markdown, no code fences, no commentary — only the script."
)


def allowed() -> bool:
    return providers.llm_ready() and bool(config.CODEGEN_ALLOW)


def _strip(text: str) -> str:
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return (fenced.group(1) if fenced else text).strip()


def generate(situation: str, task_type: str, target: str, columns: list[str]) -> str:
    user = (f"Task: {task_type}\nTarget column: {target}\nColumns: {columns}\n"
            f"Situation: {situation}\nWrite the script now.")
    return _strip(providers.llm_complete(SYSTEM, user))


def _run(script: str, data_path: str, artifact: Path, timeout: int):
    import time
    from . import trace
    start = time.time()
    with tempfile.TemporaryDirectory() as work:
        script_path = Path(work) / "experiment.py"
        script_path.write_text(script)
        try:
            proc = subprocess.run([sys.executable, str(script_path), data_path, str(artifact)],
                                  capture_output=True, text=True, timeout=timeout, cwd=work)
        except subprocess.TimeoutExpired as exc:
            trace.record("codegen_run", "python experiment.py (generated)", ms=round((time.time() - start) * 1000),
                         ok=False, error="timeout", service="local-subprocess")
            return False, None, [f"timed out after {timeout}s", "stderr: " + (exc.stderr or "")[-1200:]]
        trace.record("codegen_run", "python experiment.py (generated)", ms=round((time.time() - start) * 1000),
                     ok=(proc.returncode == 0), service="local-subprocess", exit_code=proc.returncode)
        logs: list[str] = []
        if proc.stdout.strip():
            logs.append("stdout: " + proc.stdout[-1200:])
        if proc.stderr.strip():
            logs.append("stderr: " + proc.stderr[-1200:])
        if proc.returncode != 0:
            logs.append(f"exit code {proc.returncode}")
            return False, None, logs
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return True, json.loads(line), logs
                except Exception:
                    continue
        logs.append("no JSON result line in output")
        return False, None, logs


def run_codegen(dataset_id: str, task_type: str, target: str, situation: str,
                seed: int = 42, budget: Budget | None = None, investigation_id: str | None = None) -> ExperimentRecord:
    budget = budget or Budget(timeout_s=180)
    ds = exp_store.get_dataset(dataset_id)
    if ds is None:
        raise ValueError(f"Unknown dataset: {dataset_id}")

    created = db.now()
    exp_id = hashlib.sha256(f"codegen|{dataset_id}|{created}".encode()).hexdigest()[:20]
    artifact = ARTIFACT_DIR / f"codegen-{exp_id}.joblib"
    rec = ExperimentRecord(id=exp_id, investigation_id=investigation_id, dataset_id=dataset_id,
                           data_version=ds["data_version"], task_type=task_type, modality="codegen",
                           seed=seed, budget=budget, status="running", created_at=created)
    exp_store.save_experiment(rec)

    def finish(status, **changes):
        rec.status = status
        rec.finished_at = db.now()
        for k, v in changes.items():
            setattr(rec, k, v)
        exp_store.save_experiment(rec)
        return rec

    columns = list(_read(Path(ds["stored_path"])).columns)
    try:
        script = generate(situation, task_type, target, columns)
    except Exception as exc:
        return finish("failed", reason=f"generation failed: {str(exc)[:200]}")

    ok, result, logs = _run(script, ds["stored_path"], artifact, budget.timeout_s)
    logs = (logs or []) + ["--- generated script ---", script[:4000]]
    if ok:
        return finish("completed", metrics=result, logs=logs,
                      artifact_path=str(artifact) if artifact.exists() else None)
    return finish("failed", reason="generated experiment did not complete", logs=logs)
