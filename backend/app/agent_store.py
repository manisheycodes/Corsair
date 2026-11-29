"""Persistence for Day 2 investigations.

Each investigation keeps the full analysis, the evidence and decision history
from the researcher, and the resulting plan, so a user can reopen exactly how a
cited plan was reached.
"""
from __future__ import annotations

import hashlib

from . import db
from .agent_schema import Investigation


def initialize() -> None:
    with db.connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS research_investigations (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                situation TEXT NOT NULL, investigation_json TEXT NOT NULL
            )
        """)


def save(record: Investigation) -> str:
    payload = db.dump(record.model_dump())
    with db.connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO research_investigations VALUES (?, ?, ?, ?)",
            (record.id, record.created_at, record.analysis.situation, payload),
        )
    return record.id


def new_id(situation: str, created_at: str) -> str:
    return hashlib.sha256((situation + "|" + created_at).encode()).hexdigest()[:24]


def get(inv_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM research_investigations WHERE id = ?", (inv_id,))
    return db.load(row["investigation_json"]) if row else None


def list_recent(limit: int = 20) -> list[dict]:
    rows = db.fetch_all(
        "SELECT id, created_at, situation FROM research_investigations ORDER BY created_at DESC LIMIT ?",
        (limit,),
    )
    return [dict(row) for row in rows]
