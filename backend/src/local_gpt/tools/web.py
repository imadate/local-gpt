import re

from ddgs import DDGS

from .. import prompts
from ..security.ssrf import safe_get
from .registry import clip, tool


# Individual engines fail intermittently (rate limits / blocks), so try several.
_BACKENDS = ("auto", "google", "duckduckgo", "bing", "brave")


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """DuckDuckGo search across several backends. (Model-facing description: prompts.yaml -> tools.web_search)"""
    last_error = None
    for backend in _BACKENDS:
        try:
            results = DDGS().text(query, max_results=max_results, backend=backend)
        except Exception as e:
            last_error = e
            continue
        if results:
            return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)
    return prompts.render("search_no_results", query=repr(query), error=last_error)


@tool
def fetch_url(url: str) -> str:
    """Fetch a public page as plain text, SSRF-safe. (Model-facing description: prompts.yaml -> tools.fetch_url)"""
    html = safe_get(url, headers={"User-Agent": "Mozilla/5.0"})  # public http(s) hosts only; raises ToolDenied otherwise
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return clip(re.sub(r"\s+", " ", text).strip())
