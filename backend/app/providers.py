"""External provider capability layer.

Three optional integrations live behind one check each: an OpenAI-compatible LLM
(OpenRouter, Groq, OpenAI, ...), Tavily web search, and local sentence-transformer
embeddings. Every heavy import is deferred, and every `*_ready()` returns False
when the key or library is missing — so callers fall back to Corsair's offline
behavior and nothing here is required to run the app. Every outbound call is
recorded in the activity log so it is visible.
"""
from __future__ import annotations

import time
from urllib.parse import urlsplit

from . import config


def _host(url: str) -> str:
    return urlsplit(url).netloc or url


# ---- LLM (OpenAI-compatible endpoint; provider/model chosen at runtime) ----
def llm_ready() -> bool:
    from . import settings
    return bool(settings.api_key())


def llm_complete(system: str, user: str, max_tokens: int = 2000, temperature: float = 0.2) -> str:
    from . import settings, trace
    key, base, model = settings.api_key(), settings.base_url(), settings.model()
    start = time.time()
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=base)
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature, max_tokens=max_tokens,
        )
        out = (reply.choices[0].message.content or "").strip()
        trace.record("llm", model, ms=round((time.time() - start) * 1000),
                     service=_host(base), prompt_chars=len(system) + len(user), reply_chars=len(out))
        return out
    except Exception as exc:
        trace.record("llm", model, ms=round((time.time() - start) * 1000),
                     ok=False, error=str(exc)[:200], service=_host(base))
        raise


# ---- Tavily web search ----
def tavily_ready() -> bool:
    return bool(config.TAVILY_API_KEY)


def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    from . import trace
    start = time.time()
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        res = client.search(query=query, max_results=max_results)
        out = [{"title": x.get("title", ""), "url": x.get("url", ""),
                "content": (x.get("content") or "")[:1000]} for x in res.get("results", [])]
        trace.record("web_search", f'"{query}"', ms=round((time.time() - start) * 1000),
                     service="tavily.com", results=len(out), urls=[o["url"] for o in out])
        return out
    except Exception as exc:
        trace.record("web_search", f'"{query}"', ms=round((time.time() - start) * 1000),
                     ok=False, error=str(exc)[:200], service="tavily.com")
        raise


# ---- Local embeddings (sentence-transformers) ----
_embedder = None


def embeddings_ready() -> bool:
    if str(config.EMBED_ENABLED).lower() == "off":
        return False
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(config.EMBED_MODEL)
    return _embedder


def embed(texts: list[str]) -> list[list[float]]:
    from . import trace
    start = time.time()
    model = _get_embedder()
    vectors = [vec.tolist() for vec in model.encode(texts, normalize_embeddings=True)]
    trace.record("embed", f"{config.EMBED_MODEL} x{len(texts)}",
                 ms=round((time.time() - start) * 1000), service="local")
    return vectors


def list_models(provider: str | None = None) -> list[str]:
    """Fetch the models the active (or named) provider actually serves for this key."""
    from . import settings, trace
    key, base = settings.api_key(provider), settings.base_url(provider)
    if not key:
        return []
    start = time.time()
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=base)
        ids = sorted({m.id for m in client.models.list().data})
        trace.record("models", f"{provider or settings.provider()} · {len(ids)} models",
                     ms=round((time.time() - start) * 1000), service=_host(base))
        return ids
    except Exception as exc:
        trace.record("models", provider or settings.provider(), ms=round((time.time() - start) * 1000),
                     ok=False, error=str(exc)[:200], service=_host(base))
        return []


def status() -> dict:
    return {
        "llm": llm_ready(),
        "tavily": tavily_ready(),
        "embeddings": embeddings_ready(),
        "codegen": llm_ready() and bool(config.CODEGEN_ALLOW),
        "provider": _settings().provider() if llm_ready() else None,
        "llm_model": _settings().model() if llm_ready() else None,
        "embed_model": config.EMBED_MODEL if embeddings_ready() else None,
    }


def _settings():
    from . import settings
    return settings
