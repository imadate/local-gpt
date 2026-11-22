"""Tools the agent can call. Each tool is a plain function returning a string."""

import re
import subprocess
import sys
import tempfile

import httpx
from ddgs import DDGS

MAX_OUTPUT = 6000


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + "\n…[truncated]"


def web_search(query: str, max_results: int = 5) -> str:
    results = DDGS().text(query, max_results=max_results)
    if not results:
        return "No results."
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)


def fetch_url(url: str) -> str:
    resp = httpx.get(url, follow_redirects=True, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", resp.text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return _clip(re.sub(r"\s+", " ", text).strip())


def run_python(code: str) -> str:
    """Run Python in a subprocess with a timeout. NOT a security sandbox."""
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True, text=True, timeout=20, cwd=cwd,
            )
        except subprocess.TimeoutExpired:
            return "Error: timed out after 20s"
    out = p.stdout + (f"\n[stderr]\n{p.stderr}" if p.stderr else "")
    return _clip(out.strip() or f"(no output, exit code {p.returncode})")


REGISTRY = {"web_search": web_search, "fetch_url": fetch_url, "run_python": run_python}

SCHEMAS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the internet. Use for current events or facts you are unsure about.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch_url",
        "description": "Download a web page and return its text. Use after web_search to read a result.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Execute Python code and return stdout. Use for calculations, data work, or to test code. Print results.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string"}}, "required": ["code"]}}},
]
