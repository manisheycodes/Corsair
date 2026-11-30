"""Day 3 data acquisition: uploaded, referenced, and synthetic paths.

Every dataset carries provenance (source, license, accessibility) and a content
hash as its data version, so an experiment can always name the exact data it ran
on. Synthetic generation is seeded and records its assumptions, which makes a
situation with no real data reproducibly trainable.
"""
from __future__ import annotations

import hashlib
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


def make_synthetic(task_type: str, seed: int = 42, rows: int = 300, feats: int = 6,
                   classes: int = 3, noise: float | None = None, names: list[str] | None = None,
                   note: str = "", out_dir: Path | None = None) -> DatasetRecord:
    """Generate a seeded, documented synthetic tabular dataset.

    `names`, `noise` and `note` come from AI calibration when available; otherwise
    the deterministic defaults apply.
    """
    out_dir = out_dir or UPLOAD_DIR
    rng = np.random.default_rng(seed)
    noise = 0.1 if noise is None else float(noise)
    clean = [re.sub(r"\W+", "_", str(n)).strip("_").lower() for n in (names or []) if str(n).strip()]
    cols = (clean + [f"f{i}" for i in range(len(clean), feats)])[:feats]
    x = rng.normal(size=(rows, feats))
    assumptions = [
        f"{rows} rows, {feats} features, seed {seed}.",
        "Synthetic data: performance here does not establish real-world accuracy.",
    ]
    if note:
        assumptions.append("Schema calibrated to the situation: " + note)
    if clean:
        assumptions.append("Feature names: " + ", ".join(cols))

    if task_type == "classification":
        w = rng.normal(size=feats)
        signal = x @ w
        if noise:
            signal = signal + rng.normal(scale=noise, size=rows) * (signal.std() or 1.0)
        edges = np.quantile(signal, [i / classes for i in range(1, classes)])
        y = np.digitize(signal, edges)
        assumptions.append(f"Target is a {classes}-way split of a linear signal (noise {noise}).")
        frame = pd.DataFrame(x, columns=cols)
        frame["target"] = y
    elif task_type == "regression":
        w = rng.normal(size=feats)
        y = x @ w + rng.normal(scale=max(noise, 0.01), size=rows)
        assumptions.append(f"Target is a linear combination of features plus Gaussian noise (scale {noise}).")
        frame = pd.DataFrame(x, columns=cols)
        frame["target"] = y
    elif task_type == "clustering":
        centers = rng.normal(scale=6.0, size=(classes, feats))
        idx = rng.integers(0, classes, size=rows)
        x = centers[idx] + rng.normal(scale=1.0, size=(rows, feats))
        assumptions.append(f"{classes} Gaussian blobs; no target column (unsupervised).")
        frame = pd.DataFrame(x, columns=cols)
    else:
        raise ValueError(f"Synthetic generation does not support task '{task_type}'")

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"synthetic-{task_type}-{seed}-{rows}.csv"
    frame.to_csv(dest, index=False)
    version = _version_bytes(dest)
    return DatasetRecord(
        id=_new_id("synthetic", version), kind="synthetic", filename=dest.name, stored_path=str(dest),
        data_version=version, rows=len(frame), cols=frame.shape[1],
        provenance=Provenance(source="generated", license="synthetic (no license)", accessibility="local generated"),
        assumptions=assumptions, seed=seed, created_at=db.now(),
    )
