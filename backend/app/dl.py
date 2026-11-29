"""Supported deep-learning modality: a multilayer perceptron via scikit-learn.

This is the honest scope of "DL" here: a neural network trained through the same
feature pipeline and validation as the ML path, so it is reproducible and cited
the same way. Large, convolutional, or transformer models and torch/keras
backends are out of scope in this environment, and the planner marks the choice
accordingly.
"""
from __future__ import annotations

from pathlib import Path

SUPPORTED_TASKS = {"classification", "regression"}


def supported() -> bool:
    try:
        import sklearn.neural_network  # noqa: F401
        return True
    except Exception:
        return False


def train_dl(path: Path, target: str | None, task_type: str, metric: str | None,
             artifact_path: Path, seed: int = 42) -> dict:
    if task_type not in SUPPORTED_TASKS:
        raise ValueError(f"The deep-learning modality supports {sorted(SUPPORTED_TASKS)}, not '{task_type}'")
    if not target:
        raise ValueError("A target column is required for the deep-learning modality")

    import joblib
    import pandas as pd
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline

    from .feature_engineering import prepare_features
    from .validation import build_validation_setup, resolve_metric

    frame = (pd.read_excel(path) if str(path).lower().endswith(".xlsx") else pd.read_csv(path)).dropna(subset=[target])
    val = build_validation_setup(frame, target, task_type, {})
    frame = val.frame
    x, pre, feng = prepare_features(frame, target, val.excluded_features)
    y = frame[target]
    metric, scoring, direction = resolve_metric(task_type, metric)

    model = (MLPClassifier(random_state=seed, max_iter=500) if task_type == "classification"
             else MLPRegressor(random_state=seed, max_iter=500))
    pipe = Pipeline([("preprocess", pre), ("model", model)])
    scores = cross_val_score(pipe, x, y, scoring=scoring, cv=val.cv, groups=val.groups,
                             n_jobs=1, error_score="raise")
    score = float(scores.mean())
    if direction == "lower_is_better":
        score = -score
    pipe.fit(x, y)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, artifact_path)

    return {
        "primary_metric": metric,
        "metric_direction": direction,
        "best_model": "mlp_neural_network",
        "leaderboard": [{"model": "mlp_neural_network", "metric": metric, "score": score,
                         "fold_std": float(scores.std())}],
        "rows_used": len(frame),
        "features_used": x.columns.tolist(),
        "feature_engineering": feng,
        "validation": {"method": val.method, "folds": val.folds},
        "random_seed": seed,
        "modality": "deep_learning",
        "model_card": {
            "model": "mlp_neural_network", "task_type": task_type, "primary_metric": metric,
            "validation": {"method": val.method, "folds": val.folds, "random_seed": seed},
            "limitations": [
                "A small multilayer perceptron is the supported deep-learning modality here; it is not a large, convolutional, or transformer model.",
                "Cross-validated score may not reflect production performance.",
            ],
        },
    }
