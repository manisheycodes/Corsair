"""Bounded in-memory activity log of external operations.

Records every call that leaves the process — LLM completions, web searches, page
fetches, embeddings, and generated-code runs — so you can see exactly which
service was hit, with what, and how long it took. Newest first; capped.
"""
from __future__ import annotations

import threading
from collections import deque

from . import db

_lock = threading.Lock()
_events: deque = deque(maxlen=200)
_seq = 0


def record(kind: str, detail: str, ms: int | None = None, ok: bool = True,
           error: str | None = None, **extra) -> None:
    global _seq
    with _lock:
        _seq += 1
        _events.appendleft({"seq": _seq, "at": db.now(), "kind": kind, "detail": detail,
                            "ms": ms, "ok": ok, "error": error, **extra})


def recent(limit: int = 50) -> list[dict]:
    with _lock:
        return list(_events)[:max(1, min(limit, 200))]


def clear() -> None:
    with _lock:
        _events.clear()
