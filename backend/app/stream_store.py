"""Persistence for Day 4 stream reports and refinement reports."""
from __future__ import annotations

from . import db
from .stream_schema import RefineReport, StreamReport


def initialize() -> None:
    with db.connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS stream_reports (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS refine_reports (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                dataset_id TEXT NOT NULL, record_json TEXT NOT NULL
            );
        """)


def save_stream(rec: StreamReport) -> str:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO stream_reports VALUES (?, ?, ?)",
                     (rec.id, rec.created_at, db.dump(rec.model_dump())))
    return rec.id


def get_stream(sid: str) -> dict | None:
    row = db.fetch_one("SELECT record_json FROM stream_reports WHERE id = ?", (sid,))
    return db.load(row["record_json"]) if row else None


def list_streams(limit: int = 20) -> list[dict]:
    rows = db.fetch_all("SELECT record_json FROM stream_reports ORDER BY created_at DESC LIMIT ?", (limit,))
    return [db.load(r["record_json"]) for r in rows]


def save_refinement(rec: RefineReport) -> str:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO refine_reports VALUES (?, ?, ?, ?)",
                     (rec.id, rec.created_at, rec.dataset_id, db.dump(rec.model_dump())))
    return rec.id


def get_refinement(rid: str) -> dict | None:
    row = db.fetch_one("SELECT record_json FROM refine_reports WHERE id = ?", (rid,))
    return db.load(row["record_json"]) if row else None


def list_refinements(limit: int = 20) -> list[dict]:
    rows = db.fetch_all("SELECT record_json FROM refine_reports ORDER BY created_at DESC LIMIT ?", (limit,))
    return [db.load(r["record_json"]) for r in rows]
