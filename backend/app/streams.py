"""Imperfect stream replay.

Replays a frame one event at a time through a trained model, applying realistic
degradations — missingness, noise, feature drift, and label delay. This is
inference only: the model is never updated mid-stream. An event is scored only
once its label has arrived, with the metric appropriate to the task.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import db
from .evaluation import default_metric
from .stream_schema import StreamReport, StreamScenario

PRESETS = {
    "clean": StreamScenario(),
    "noisy": StreamScenario(noise=0.3, missingness=0.1),
    "delayed": StreamScenario(label_delay=5),
    "drifting": StreamScenario(drift=1.0, noise=0.1),
    "harsh": StreamScenario(missingness=0.15, noise=0.3, label_delay=5, drift=0.8),
}


def _numeric(frame: pd.DataFrame, target: str) -> list[str]:
    return [c for c in frame.columns if c != target and pd.api.types.is_numeric_dtype(frame[c])]


def run_stream(artifact_path, frame: pd.DataFrame, target: str, task_type: str,
               scenario: StreamScenario, source: str, held_out: bool,
               seed: int = 42, window: int = 25) -> StreamReport:
    import joblib

    if task_type not in {"classification", "regression"}:
        raise ValueError("Stream scoring needs labels; only supervised tasks are supported")

    rng = np.random.default_rng(seed)
    model = joblib.load(artifact_path)
    num = _numeric(frame, target)
    means = frame[num].mean()
    stds = frame[num].std().replace(0, 1.0)
    y_true = frame[target].to_numpy()
    n = len(frame)

    n_missing = failures = scored = pending = 0
    acc_correct = 0
    acc_err = 0.0
    win_correct = 0
    win_err = 0.0
    win_n = 0
    windows: list[dict] = []
    is_cls = task_type == "classification"

    for i in range(n):
        feats = frame.iloc[i].drop(labels=[target]).copy()
        if scenario.drift and num:
            feats[num] = feats[num] + scenario.drift * stds * (i / max(n - 1, 1))
        if scenario.noise and num:
            feats[num] = feats[num] + rng.normal(0, scenario.noise, len(num)) * stds.to_numpy()
        if scenario.missingness and num:
            for col in num:
                if rng.random() < scenario.missingness:
                    feats[col] = means[col]      # impute with training mean, and count it
                    n_missing += 1
        try:
            pred = model.predict(pd.DataFrame([feats]))[0]
        except Exception as exc:                 # one bad event never stops the stream
            failures += 1
            continue

        if i + scenario.label_delay < n:         # label has arrived -> score
            scored += 1
            win_n += 1
            if is_cls:
                hit = int(pred == y_true[i])
                acc_correct += hit
                win_correct += hit
            else:
                err = abs(float(pred) - float(y_true[i]))
                acc_err += err
                win_err += err
            if win_n >= window:
                windows.append({"through_event": i + 1,
                                ("accuracy" if is_cls else "mae"):
                                    round(win_correct / win_n if is_cls else win_err / win_n, 4)})
                win_correct = win_err = win_n = 0
        else:
            pending += 1                         # label delayed past end of stream

    metric_name = default_metric(task_type)
    metric_value = None
    if scored:
        metric_value = round(acc_correct / scored if is_cls else acc_err / scored, 4)

    return StreamReport(
        id=hashlib.sha256(f"{source}|{db.now()}".encode()).hexdigest()[:16],
        source=source, held_out=held_out, task_type=task_type, scenario=scenario,
        n_events=n, n_scored=scored, n_pending_labels=pending, n_missing_cells=n_missing,
        n_failures=failures, metric_name=metric_name, metric_value=metric_value, windows=windows,
        notes=[
            "Stream inference only; the model is not updated online.",
            "Events are scored only once their label has arrived.",
            ("Streamed data was withheld from training." if held_out
             else "Streamed data overlaps training; for held-out evaluation, stream a refinement's eval split."),
        ],
        created_at=db.now(),
    )
