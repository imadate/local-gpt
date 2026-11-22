import re

import httpx
from ddgs import DDGS

from .registry import clip, tool


# Individual engines fail intermittently (rate limits / blocks), so try several.
_BACKENDS = ("auto", "google", "duckduckgo", "bing", "brave")


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the internet. Use for current events or facts you are unsure about. Keep the query short."""
    last_error = None
    for backend in _BACKENDS:
        try:
            results = DDGS().text(query, max_results=max_results, backend=backend)
        except Exception as e:
            last_error = e
            continue
        if results:
            return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)
    return f"No results found for {query!r} ({last_error}). Try a shorter or differently worded query."


@tool
def fetch_url(url: str) -> str:
    """Download a web page and return its text. Use after web_search to read a result."""
    resp = httpx.get(url, follow_redirects=True, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", resp.text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return clip(re.sub(r"\s+", " ", text).strip())
