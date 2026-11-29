"""External provider capability layer.

Three optional integrations live behind one check each: an OpenAI-compatible LLM
(OpenRouter, Groq, OpenAI, ...), Tavily web search, and local sentence-transformer
embeddings. Every heavy import is deferred, and every `*_ready()` returns False
when the key or library is missing — so callers fall back to Corsair's offline
behavior and nothing here is required to run the app.
"""
from __future__ import annotations

from . import config


# ---- LLM (OpenAI-compatible endpoint) ----
def llm_ready() -> bool:
    return bool(config.LLM_API_KEY)


def llm_complete(system: str, user: str, max_tokens: int = 2000, temperature: float = 0.2) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    reply = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature, max_tokens=max_tokens,
    )
    return (reply.choices[0].message.content or "").strip()


# ---- Tavily web search ----
def tavily_ready() -> bool:
    return bool(config.TAVILY_API_KEY)


def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    from tavily import TavilyClient
    client = TavilyClient(api_key=config.TAVILY_API_KEY)
    res = client.search(query=query, max_results=max_results)
    return [{"title": x.get("title", ""), "url": x.get("url", ""),
             "content": (x.get("content") or "")[:1000]} for x in res.get("results", [])]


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
    model = _get_embedder()
    return [vec.tolist() for vec in model.encode(texts, normalize_embeddings=True)]


def status() -> dict:
    return {
        "llm": llm_ready(),
        "tavily": tavily_ready(),
        "embeddings": embeddings_ready(),
        "codegen": llm_ready() and bool(config.CODEGEN_ALLOW),
        "llm_model": config.LLM_MODEL if llm_ready() else None,
        "embed_model": config.EMBED_MODEL if embeddings_ready() else None,
    }
