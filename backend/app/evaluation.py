"""Task-specific evaluation on reserved, untouched data.

Supervised scoring only — a metric is meaningful just where ground-truth labels
exist. The split reserves an evaluation portion that training never sees.
"""
from __future__ import annotations

import math

import pandas as pd

HIGHER_IS_BETTER = {"accuracy": True, "r2": True, "mae": False, "rmse": False}


def default_metric(task_type: str) -> str:
    return "accuracy" if task_type == "classification" else "mae"


def split_frame(frame: pd.DataFrame, seed: int, eval_frac: float = 0.25):
    """Deterministic train/eval split; the eval rows are withheld from training."""
    evl = frame.sample(frac=eval_frac, random_state=seed)
    trn = frame.drop(evl.index)
    return trn.reset_index(drop=True), evl.reset_index(drop=True)


def score_artifact(artifact_path, eval_frame: pd.DataFrame, target: str,
                   task_type: str, metric: str | None = None) -> tuple[str, float]:
    import joblib
    import numpy as np

    model = joblib.load(artifact_path)
    x = eval_frame.drop(columns=[target])
    y = eval_frame[target].to_numpy()
    pred = model.predict(x)
    metric = metric or default_metric(task_type)

    if task_type == "classification":
        value = float((pred == y).mean())          # accuracy
    elif metric == "rmse":
        value = float(math.sqrt(((pred - y) ** 2).mean()))
    else:
        value = float(np.abs(pred - y).mean())      # mae
    return metric, value


def skill(pred, truth, train_truth, task_type: str) -> dict:
    """How far a model beats a naive guess learned from the training labels.

    0 means no better than guessing, 1 is perfect. Classification uses macro F1,
    so a rare class cannot be ignored; regression uses mean absolute error.
    """
    import numpy as np
    from sklearn.metrics import f1_score

    pred, truth, train_truth = np.asarray(pred), np.asarray(truth), np.asarray(train_truth)
    if task_type == "classification":
        values, counts = np.unique(train_truth, return_counts=True)
        guess = np.full(len(truth), values[counts.argmax()])
        labels = np.unique(np.concatenate([truth, train_truth]))
        score, base = (float(f1_score(truth, p, labels=labels, average="macro", zero_division=0))
                       for p in (pred, guess))
        value = (score - base) / (1 - base) if base < 1 else 0.0
        return {"metric": "macro_f1", "value": round(score, 4), "baseline": round(base, 4),
                "accuracy": round(float((pred == truth).mean()), 4), "skill": round(value, 4)}
    score = float(np.abs(pred - truth).mean())
    base = float(np.abs(np.median(train_truth) - truth).mean())
    return {"metric": "mae", "value": round(score, 4), "baseline": round(base, 4),
            "skill": round(1 - score / base, 4) if base else 0.0}


def better(candidate: float, incumbent: float, metric: str) -> bool:
    if HIGHER_IS_BETTER.get(metric, True):
        return candidate > incumbent
    return candidate < incumbent
