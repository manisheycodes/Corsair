"""Persistence for Day 5 report bundles."""
from __future__ import annotations

from . import db
from .report_schema import ReportBundle


def initialize() -> None:
    with db.connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                title TEXT NOT NULL, record_json TEXT NOT NULL
            )
        """)


def save(rec: ReportBundle) -> str:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO reports VALUES (?, ?, ?, ?)",
                     (rec.id, rec.created_at, rec.title, db.dump(rec.model_dump())))
    return rec.id


def get(rid: str) -> dict | None:
    row = db.fetch_one("SELECT record_json FROM reports WHERE id = ?", (rid,))
    return db.load(row["record_json"]) if row else None


def list_recent(limit: int = 20) -> list[dict]:
    rows = db.fetch_all("SELECT record_json FROM reports ORDER BY created_at DESC LIMIT ?", (limit,))
    return [db.load(r["record_json"]) for r in rows]
