"""Runtime LLM selection — which provider and model are active right now.

Starts from config/.env and can be changed live from the UI. API keys are never
held here; they stay in .env and are looked up per provider, so switching in the
UI picks that provider's configured key.
"""
from __future__ import annotations

import threading

from . import config

_lock = threading.Lock()
_provider = config.LLM_PROVIDER if config.LLM_PROVIDER in config.PROVIDER_BASES else "openrouter"
_models = dict(config.PROVIDER_MODELS)


def provider() -> str:
    return _provider


def model(name: str | None = None) -> str:
    return _models.get(name or _provider, "")


def base_url(name: str | None = None) -> str:
    return config.PROVIDER_BASES.get(name or _provider, config.LLM_BASE_URL)


def api_key(name: str | None = None) -> str | None:
    return config.PROVIDER_KEYS.get(name or _provider)


def set_provider(name: str) -> None:
    if name not in config.PROVIDER_BASES:
        raise ValueError(f"Unknown provider: {name}")
    global _provider
    with _lock:
        _provider = name


def set_model(name: str, value: str) -> None:
    if name not in config.PROVIDER_BASES:
        raise ValueError(f"Unknown provider: {name}")
    with _lock:
        _models[name] = value.strip()


def snapshot() -> dict:
    return {
        "provider": _provider,
        "model": model(),
        "has_key": bool(api_key()),
        "providers": [
            {"name": p, "base_url": config.PROVIDER_BASES[p], "model": _models.get(p, ""),
             "has_key": bool(config.PROVIDER_KEYS.get(p))}
            for p in config.PROVIDER_BASES
        ],
    }
