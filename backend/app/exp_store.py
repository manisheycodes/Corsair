"""Persistence for Day 3 datasets and experiments."""
from __future__ import annotations

from . import db
from .exp_schema import DatasetRecord, ExperimentRecord


def initialize() -> None:
    with db.connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiment_datasets (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,
                data_version TEXT NOT NULL, record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, investigation_id TEXT,
                dataset_id TEXT NOT NULL, status TEXT NOT NULL, record_json TEXT NOT NULL
            );
        """)


def save_dataset(rec: DatasetRecord) -> str:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO experiment_datasets VALUES (?, ?, ?, ?, ?)",
                     (rec.id, rec.created_at, rec.kind, rec.data_version, db.dump(rec.model_dump())))
    return rec.id


def get_dataset(ds_id: str) -> dict | None:
    row = db.fetch_one("SELECT record_json FROM experiment_datasets WHERE id = ?", (ds_id,))
    return db.load(row["record_json"]) if row else None


def list_datasets(limit: int = 20) -> list[dict]:
    rows = db.fetch_all(
        "SELECT record_json FROM experiment_datasets ORDER BY created_at DESC LIMIT ?", (limit,))
    return [db.load(r["record_json"]) for r in rows]


def save_experiment(rec: ExperimentRecord) -> str:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO experiments VALUES (?, ?, ?, ?, ?, ?)",
                     (rec.id, rec.created_at, rec.investigation_id, rec.dataset_id,
                      rec.status, db.dump(rec.model_dump())))
    return rec.id


def get_experiment(exp_id: str) -> dict | None:
    row = db.fetch_one("SELECT record_json FROM experiments WHERE id = ?", (exp_id,))
    return db.load(row["record_json"]) if row else None


def list_experiments(limit: int = 20) -> list[dict]:
    rows = db.fetch_all("SELECT record_json FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,))
    return [db.load(r["record_json"]) for r in rows]
