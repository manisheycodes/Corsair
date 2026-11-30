"""Local semantic retrieval over curated cases.

Embeds each case once with a local sentence-transformer and stores the vector in
SQLite; queries are ranked by cosine similarity. Entirely optional: when the
model isn't installed (or is turned off) this reports not-ready and retrieval
falls back to the deterministic lexical baseline.
"""
from __future__ import annotations

import json

from . import config, db, providers
from .research_retrieval import tokens
from .research_store import get_case, list_cases


MIN_SIM = 0.30      # cosine floor: below this a case is not relevant enough to cite


def ready() -> bool:
    return providers.embeddings_ready()


def _init() -> None:
    with db.connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS case_vectors (case_id TEXT PRIMARY KEY, model TEXT, vector TEXT)")


def _case_text(case: dict) -> str:
    return " ".join([case["title"], case["domain"], case["situation"],
                     case["dataset_name"] or "", *case["models"], *case["features"]])


def ensure_vectors() -> int:
    """Embed any case that has no vector for the active model. Returns how many were added."""
    if not ready():
        return 0
    _init()
    have = {r["case_id"] for r in db.fetch_all(
        "SELECT case_id FROM case_vectors WHERE model = ?", (config.EMBED_MODEL,))}
    todo = [c for c in list_cases() if c["id"] not in have]
    if not todo:
        return 0
    vectors = providers.embed([_case_text(c) for c in todo])
    with db.connection() as conn:
        for case, vec in zip(todo, vectors):
            conn.execute("INSERT OR REPLACE INTO case_vectors VALUES (?, ?, ?)",
                         (case["id"], config.EMBED_MODEL, json.dumps(vec)))
    return len(todo)


def semantic_search(query: str, task_type: str | None = None, limit: int = 5) -> list[dict]:
    if not ready():
        return []
    _init()
    try:
        qvec = providers.embed([query])[0]
    except Exception:
        return []
    rows = db.fetch_all("SELECT case_id, vector FROM case_vectors WHERE model = ?", (config.EMBED_MODEL,))
    if not rows:
        return []
    qterms = tokens(query)
    scored: list[dict] = []
    for row in rows:
        case = get_case(row["case_id"])
        if not case or (task_type and case["task_type"] != task_type):
            continue
        vec = json.loads(row["vector"])
        cosine = sum(a * b for a, b in zip(qvec, vec))      # vectors are normalized
        if cosine < MIN_SIM:                                 # too unrelated to cite
            continue
        cterms = tokens(" ".join([case["title"], case["domain"], case["situation"],
                                  *case["models"], *case["features"]]))
        scored.append({"case": case, "relevance_score": round(cosine * 100),
                       "matched_terms": sorted(qterms & cterms), "semantic": True})
    return sorted(scored, key=lambda x: (-x["relevance_score"], x["case"]["id"]))[:limit]
