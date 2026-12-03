"""Isolated training entry point.

Run as a subprocess (``python -m app.run_train <job.json> <out.json>``) so a
training job is contained in its own process with its own wall-clock budget.
Heavy ML/DL imports are deferred into each branch so the process only loads what
the job needs. The 'stub' modality exists for testing the isolation mechanism
itself without pulling in a training framework.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _truncate(path: str, max_rows: int) -> str:
    import pandas as pd
    p = Path(path)
    frame = pd.read_excel(p) if p.suffix.lower() == ".xlsx" else pd.read_csv(p)
    if len(frame) <= max_rows:
        return path
    out = p.with_name(p.stem + f".capped{max_rows}.csv")
    frame.head(max_rows).to_csv(out, index=False)
    return str(out)


def run(job: dict) -> dict:
    modality = job["modality"]

    if modality == "stub":            # test-only: exercises isolation + budget
        import time
        time.sleep(job.get("sleep", 0))
        if job.get("fail"):
            raise RuntimeError(job.get("fail_msg", "stub failure"))
        return job.get("result", {"best_model": "stub", "leaderboard": []})

    path = job["path"]
    if job.get("max_rows"):
        path = _truncate(path, int(job["max_rows"]))

    if modality == "ml":
        from .ml import train
        return train(Path(path), job.get("target"), job["task_type"],
                     job.get("metric"), Path(job["artifact"]),
                     {"models": job.get("models"), "wide": job.get("wide", False)})
    if modality == "dl":
        from .dl import train_dl
        return train_dl(Path(path), job.get("target"), job["task_type"],
                        job.get("metric"), Path(job["artifact"]), int(job.get("seed", 42)))
    raise ValueError(f"Unknown modality: {modality}")


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    result = run(job)
    Path(sys.argv[2]).write_text(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
