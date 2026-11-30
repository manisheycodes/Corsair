"""AI-calibrated synthetic dataset schema.

When an LLM is available it tailors the stand-in dataset to the situation —
feature count, relevant feature names, number of classes, and difficulty — so
the synthetic data resembles the real problem instead of a generic blob. Without
a key it returns a deterministic default. The call is recorded in the trace.
"""
from __future__ import annotations

import json
import re

from . import providers

DEFAULT = {"n_features": 6, "n_classes": 3, "noise": 0.1, "feature_names": [],
           "notes": "default schema (no LLM)", "calibrated": False}

SYSTEM = (
    "You design a small synthetic TABULAR dataset that stands in for a described situation so a model can be "
    "prototyped. Respond with ONLY a JSON object, no prose or code fences: "
    "{n_features (int 3-20), n_classes (int 2-6; for classification only), noise (float 0-1, higher = harder), "
    "feature_names (array of exactly n_features short snake_case names relevant to the situation), "
    "notes (one sentence describing the schema)}."
)


def _json(raw: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    text = fenced.group(1) if fenced else raw
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON in reply")
    return json.loads(text[start:end + 1])


def calibrate(situation: str, task_type: str) -> dict:
    if not providers.llm_ready():
        return dict(DEFAULT)
    from . import trace
    try:
        data = _json(providers.llm_complete(
            SYSTEM, f"Situation: {situation}\nTask: {task_type}\nDesign the schema. JSON only.", max_tokens=500))
        n = max(3, min(20, int(data.get("n_features", 6))))
        classes = max(2, min(6, int(data.get("n_classes", 3))))
        noise = max(0.0, min(1.0, float(data.get("noise", 0.1))))
        names = [re.sub(r"\W+", "_", str(x)).strip("_").lower() for x in data.get("feature_names", [])][:n]
        notes = str(data.get("notes", ""))[:200]
        trace.record("calibrate", f"{task_type} schema · {n} features · {classes} classes · noise {noise}",
                     service="llm", features=names)
        return {"n_features": n, "n_classes": classes, "noise": noise,
                "feature_names": names, "notes": notes, "calibrated": True}
    except Exception:
        return dict(DEFAULT)
