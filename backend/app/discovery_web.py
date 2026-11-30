"""Targeted web discovery with semantic extraction.

Day 1 deliberately deferred novel discovery; this is the bounded version. Given
a small frontier of candidate source URLs it fetches each within strict size and
time limits, pulls a light semantic summary (title, headings, matched terms),
and returns the results as *unreviewed candidates*. It never writes to the
curated case library and never rewrites existing scientific claims — the
researcher decides what, if anything, to do with these candidates.

The fetcher is injectable so the whole module runs offline in tests and only
reaches the network when a real fetcher is supplied and online use is allowed.
"""
from __future__ import annotations

from html.parser import HTMLParser
from urllib.request import Request, urlopen

from .research_retrieval import tokens

MAX_SOURCES = 3
MAX_BYTES = 1_000_000
TIMEOUT = 8


class _Extract(HTMLParser):
    """Collect the page title and section headings only."""

    def __init__(self):
        super().__init__()
        self._tag = None
        self.title = ""
        self.headings: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in {"title", "h1", "h2", "h3"}:
            self._tag = tag

    def handle_endtag(self, tag):
        if tag == self._tag:
            self._tag = None

    def handle_data(self, data):
        text = data.strip()
        if not text or self._tag is None:
            return
        if self._tag == "title":
            self.title += text
        else:
            self.headings.append(text)


def default_fetch(url: str) -> str:
    """Bounded HTML GET. Used only when a caller opts into real online discovery."""
    import time
    from urllib.parse import urlsplit
    from . import trace
    start = time.time()
    try:
        request = Request(url, headers={"User-Agent": "CorsairResearch/0.2"})
        with urlopen(request, timeout=TIMEOUT) as response:
            if "html" not in response.headers.get("Content-Type", ""):
                raise ValueError("Discovery supports HTML evidence pages only")
            content = response.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise ValueError("Source exceeds the 1 MB discovery limit")
        trace.record("web_fetch", url, ms=round((time.time() - start) * 1000),
                     service=urlsplit(url).netloc, bytes=len(content))
        return content.decode("utf-8", errors="replace")
    except Exception as exc:
        trace.record("web_fetch", url, ms=round((time.time() - start) * 1000),
                     ok=False, error=str(exc)[:200], service=urlsplit(url).netloc)
        raise


def _summarize(url: str, html: str, query: str) -> dict:
    parser = _Extract()
    parser.feed(html)
    terms = tokens(query)
    text_terms = tokens(parser.title + " " + " ".join(parser.headings))
    return {
        "url": url,
        "title": parser.title[:300],
        "headings": parser.headings[:10],
        "matched_terms": sorted(terms & text_terms),
        "confidence": "extracted_unreviewed",
    }


def discover(query: str, urls: list[str] | None = None, fetcher=None,
             max_sources: int = MAX_SOURCES) -> dict:
    """Fetch a bounded frontier and return unreviewed, cited candidate summaries.

    When no explicit fetcher is supplied and Tavily is configured, this runs a
    real web search instead of fetching a fixed frontier.
    """
    if fetcher is None:
        from . import providers
        if providers.tavily_ready():
            try:
                hits = providers.tavily_search(query, max_results=max_sources)
            except Exception as exc:
                return {"status": "failed", "source": "tavily", "checked": 0, "failed": 1,
                        "candidates": [], "errors": [{"url": "tavily", "error": str(exc)[:300]}]}
            cands = [{"url": h["url"], "title": h["title"][:300], "headings": [],
                      "snippet": h["content"][:500], "via": "tavily", "confidence": "extracted_unreviewed",
                      "matched_terms": sorted(tokens(query) & tokens(h["title"] + " " + h["content"]))}
                     for h in hits]
            return {"status": "completed", "source": "tavily", "checked": len(cands),
                    "failed": 0, "candidates": cands, "errors": []}

    frontier = (urls or [])[:max_sources]
    if not frontier:
        return {"status": "skipped", "reason": "no candidate sources",
                "checked": 0, "failed": 0, "candidates": [], "errors": []}
    fetch = fetcher or default_fetch
    candidates: list[dict] = []
    errors: list[dict] = []
    for url in frontier:
        try:
            candidates.append(_summarize(url, fetch(url), query))
        except Exception as exc:  # bounded, per-source; one bad page never aborts the rest
            errors.append({"url": url, "error": str(exc)[:300]})
    return {"status": "completed", "checked": len(frontier), "failed": len(errors),
            "candidates": candidates, "errors": errors}
