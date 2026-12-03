"""Day 3 data acquisition: uploaded, referenced, and synthetic paths.

Every dataset carries provenance (source, license, accessibility) and a content
hash as its data version, so an experiment can always name the exact data it ran
on. Synthetic generation is seeded and records its assumptions, which makes a
situation with no real data reproducibly trainable.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .config import UPLOAD_DIR
from .exp_schema import DatasetRecord, Provenance

MAX_REF_BYTES = 10_000_000


def _version_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)


def _profile(path: Path) -> tuple[int, int]:
    frame = _read(path)
    return len(frame), frame.shape[1]


def _new_id(kind: str, version: str) -> str:
    return hashlib.sha256((kind + ":" + version).encode()).hexdigest()[:20]


def register_uploaded(path: str | Path, source: str = "user upload",
                      license: str = "unspecified", accessibility: str = "local file") -> DatasetRecord:
    p = Path(path)
    version = _version_bytes(p)
    rows, cols = _profile(p)
    return DatasetRecord(
        id=_new_id("uploaded", version), kind="uploaded", filename=p.name, stored_path=str(p),
        data_version=version, rows=rows, cols=cols,
        provenance=Provenance(source=source, license=license, accessibility=accessibility),
        created_at=db.now(),
    )


def register_referenced(url: str, license: str = "unspecified", fetcher=None,
                        out_dir: Path | None = None) -> DatasetRecord:
    """Record a dataset by reference, retaining source/license/accessibility.

    Offline-safe: with no fetcher the reference is recorded without downloading.
    When a fetcher is supplied the file is pulled within a size bound and versioned.
    """
    if fetcher is None:
        version = "ref:" + hashlib.sha256(url.encode()).hexdigest()[:12]
        return DatasetRecord(
            id=_new_id("referenced", version), kind="referenced",
            filename=url.rsplit("/", 1)[-1] or "reference", stored_path="",
            data_version=version, provenance=Provenance(source=url, license=license,
                                                        accessibility="referenced, not downloaded"),
            created_at=db.now(),
        )
    content = fetcher(url)
    if len(content) > MAX_REF_BYTES:
        raise ValueError("Referenced dataset exceeds the 10 MB download limit")
    out_dir = out_dir or UPLOAD_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / (url.rsplit("/", 1)[-1] or "reference.csv")
    dest.write_bytes(content)
    version = _version_bytes(dest)
    rows, cols = _profile(dest)
    return DatasetRecord(
        id=_new_id("referenced", version), kind="referenced", filename=dest.name, stored_path=str(dest),
        data_version=version, rows=rows, cols=cols,
        provenance=Provenance(source=url, license=license, accessibility="downloaded"),
        created_at=db.now(),
    )


MIN_CLASS_ROWS = 5        # enough for stratified folds and a reserved eval split


def _column_names(names: list[str], feats: int, target: str) -> list[str]:
    """Clean, unique column names padded to `feats`, never clashing with the target."""
    out: list[str] = []
    for i in range(feats):
        base = re.sub(r"\W+", "_", str(names[i])).strip("_").lower() if i < len(names) else ""
        base = name = base or f"f{i}"
        n = 2
        while name in out or name == target:
            name, n = f"{base}_{n}", n + 1
        out.append(name)
    return out


def _split_by_balance(signal: np.ndarray, balance: list[float]) -> np.ndarray:
    """Label rows by signal rank so the class counts follow `balance`."""
    rows, k = len(signal), len(balance)
    floor = min(MIN_CLASS_ROWS, rows // k)
    shares = np.asarray(balance, dtype=float) / sum(balance)
    counts = np.maximum(np.floor(shares * rows).astype(int), floor)
    while counts.sum() != rows:
        if counts.sum() < rows:
            counts[int(np.argmax(shares * rows - counts))] += 1
        else:
            counts[int(np.argmax(counts))] -= 1
    y = np.empty(rows, dtype=int)
    y[np.argsort(signal, kind="stable")] = np.repeat(np.arange(k), counts)
    return y


def _typed(values: np.ndarray, kind: str):
    """Express a standard-normal signal as the column type the schema asks for."""
    if kind == "integer":
        return np.clip(np.round(50 + 15 * values), 0, None).astype(int)
    if kind == "boolean":
        return (values > 0).astype(int)
    if kind == "categorical":
        return np.array(["a", "b", "c", "d"])[np.digitize(values, [-0.67, 0.0, 0.67])]
    if kind == "datetime":
        days = np.clip(np.round((values + 4) / 8 * 730), 0, 730).astype(int)
        return (pd.Timestamp("2024-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    return values


STRUCTURES = {"linear": "a linear signal", "threshold": "step-like rules with an interaction",
              "interaction": "columns whose effects depend on each other", "smooth": "a smooth non-linear signal"}


def _signal(x: np.ndarray, w: np.ndarray, structure: str, rng: np.random.Generator) -> np.ndarray:
    """The hidden rule behind a target: a straight line, step-like rules, or smooth curves."""
    if structure == "threshold":
        cuts = rng.normal(scale=0.5, size=x.shape[1])
        return 2 * ((x > cuts) @ w) + 1.5 * np.sign(x[:, 0] * x[:, 1])
    if structure == "interaction":
        return 0.5 * (x @ w) + (x[:, :-1] * x[:, 1:]) @ w[1:]
    if structure == "smooth":
        return np.sin(1.5 * x) @ w + 0.5 * (x[:, :2] ** 2).sum(axis=1)
    return x @ w


def make_synthetic(task_type: str, seed: int = 42, rows: int = 300, feats: int = 6,
                   classes: int = 3, noise: float | None = None, names: list[str] | None = None,
                   note: str = "", out_dir: Path | None = None, target: str = "target",
                   balance: list[float] | None = None, columns: list[dict] | None = None,
                   source: str = "default", structure: str = "linear",
                   concept_seed: int | None = None) -> DatasetRecord:
    """Generate a seeded, documented synthetic tabular dataset.

    `names`, `noise` and `note` come from AI calibration when available; otherwise
    the deterministic defaults apply. An agent-designed schema also supplies the
    `target` name, the class `balance` and typed `columns`. `structure` picks the
    hidden rule; a fixed `concept_seed` makes batches with different seeds follow
    the same rule, so they can be combined or held out from each other.
    """
    out_dir = out_dir or UPLOAD_DIR
    rng = np.random.default_rng(seed)
    concept = rng if concept_seed is None else np.random.default_rng(concept_seed)
    noise = 0.1 if noise is None else float(noise)
    target = "" if task_type == "clustering" else (target or "target")
    clean = [str(n) for n in (names or []) if str(n).strip()]
    cols = _column_names(clean, feats, target)
    types = {c.get("name"): c.get("type") for c in (columns or []) if c.get("role") != "target"}
    x = rng.normal(size=(rows, feats))
    assumptions = [
        f"{rows} rows, {feats} features, seed {seed}.",
        "Synthetic data: performance here does not establish real-world accuracy.",
    ]
    if note:
        assumptions.append("Schema calibrated to the situation: " + note)
    if clean:
        assumptions.append("Feature names: " + ", ".join(cols))
    if types:
        typed = [f"{c} ({types[c]})" for c in cols if types.get(c, "numeric") != "numeric"]
        assumptions.append("Numeric columns are standardised; units are descriptive only."
                           + (" Typed columns: " + ", ".join(typed) + "." if typed else ""))

    if task_type == "classification":
        w = concept.normal(size=feats)
        signal = _signal(x, w, structure, concept)
        if noise:
            signal = signal + rng.normal(scale=noise, size=rows) * (signal.std() or 1.0)
        if balance and len(balance) == classes:
            y = _split_by_balance(signal, balance)
            counts = ", ".join(f"{i}: {c}" for i, c in enumerate(np.bincount(y, minlength=classes)))
            assumptions.append(f"Class balance follows the designed schema; rows per class {counts}.")
        else:
            edges = np.quantile(signal, [i / classes for i in range(1, classes)])
            y = np.digitize(signal, edges)
        assumptions.append(f"Target is a {classes}-way split of {STRUCTURES[structure]} (noise {noise}).")
        frame = pd.DataFrame(x, columns=cols)
        frame[target] = y
    elif task_type == "regression":
        w = concept.normal(size=feats)
        y = _signal(x, w, structure, concept) + rng.normal(scale=max(noise, 0.01), size=rows)
        assumptions.append(f"Target follows {STRUCTURES[structure]} plus Gaussian noise (scale {noise}).")
        frame = pd.DataFrame(x, columns=cols)
        frame[target] = y
    elif task_type == "clustering":
        centers = concept.normal(scale=6.0, size=(classes, feats))
        idx = rng.integers(0, classes, size=rows)
        x = centers[idx] + rng.normal(scale=1.0 + noise, size=(rows, feats))
        assumptions.append(f"{classes} Gaussian blobs; no target column (unsupervised, noise {noise}).")
        frame = pd.DataFrame(x, columns=cols)
    else:
        raise ValueError(f"Synthetic generation does not support task '{task_type}'")

    for col in cols:
        kind = types.get(col, "numeric")
        if kind != "numeric":
            spread = frame[col].std() or 1.0
            frame[col] = _typed(((frame[col] - frame[col].mean()) / spread).to_numpy(), kind)

    # A schema-specific suffix keeps one design from overwriting another's file.
    shape = json.dumps([feats, classes, noise, cols, target, balance, types, structure, concept_seed],
                       sort_keys=True)
    tag = hashlib.sha256(shape.encode()).hexdigest()[:8]
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"synthetic-{task_type}-{seed}-{rows}-{tag}.csv"
    frame.to_csv(dest, index=False)
    version = _version_bytes(dest)
    return DatasetRecord(
        id=_new_id("synthetic", version), kind="synthetic", filename=dest.name, stored_path=str(dest),
        data_version=version, rows=len(frame), cols=frame.shape[1],
        provenance=Provenance(source="generated", license="synthetic (no license)", accessibility="local generated"),
        assumptions=assumptions, seed=seed, target=target, schema_source=source, created_at=db.now(),
    )
