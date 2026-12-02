"""Loads prompts.yaml (override the path with LOCAL_GPT_PROMPTS). Re-read whenever the file changes.

All model-facing text lives in that file; code only asks for it by name:
    prompts.get("system")                       -> str
    prompts.render("tool_blocked", reason="x")  -> str with {reason} filled in
    prompts.tool_description("web_search")      -> str | None
"""

import hashlib
import logging
import os
from pathlib import Path

import yaml

log = logging.getLogger("uvicorn.error")
PATH = Path(os.getenv("LOCAL_GPT_PROMPTS") or Path(__file__).resolve().parents[2] / "prompts.yaml")

REQUIRED = {
    "": ["system", "hardened_note", "tools", "messages", "classifier"],
    "messages": ["tool_blocked", "tool_denied_by_user", "tool_unavailable", "search_no_results", "untrusted_notice", "prompt_refusal", "identity",
                 "model_unreachable", "model_timeout", "model_missing", "empty_answer", "generic_error"],
}
_cache: dict = {"mtime": None, "data": {}, "hash": ""}


def _load() -> dict:
    try:
        mtime = PATH.stat().st_mtime
    except FileNotFoundError:
        raise RuntimeError(f"Prompt file not found: {PATH}") from None
    if mtime != _cache["mtime"]:
        try:
            text = PATH.read_text()
            data = yaml.safe_load(text)
            if not isinstance(data, dict):
                raise ValueError("top level must be a mapping")
            for section, keys in REQUIRED.items():
                node = data if not section else data.get(section)
                if not isinstance(node, dict):
                    raise ValueError(f"`{section}` must be a mapping")
                missing = [k for k in keys if k not in node]
                if missing:
                    raise ValueError(f"missing {', '.join((section + '.' if section else '') + k for k in missing)}")
            for k in ("system", "hardened_note", "classifier"):
                if not isinstance(data[k], str) or not data[k].strip():
                    raise ValueError(f"`{k}` must be non-empty text")
            _cache.update(mtime=mtime, data=data, hash=hashlib.sha256(text.encode()).hexdigest()[:16])
            log.info("loaded %s", PATH)
        except Exception as e:  # keep the last good prompts rather than break a running server
            if _cache["mtime"] is None:
                raise RuntimeError(f"Invalid prompt file {PATH}: {e}") from e
            _cache["mtime"] = mtime
            log.warning("ignoring invalid %s (%s); keeping previous prompts", PATH, e)
    return _cache["data"]


def get(name: str) -> str:
    """A top-level prompt (`system`, `hardened_note`, `classifier`) or a message as `messages.<key>`."""
    node = _load()
    for part in name.split("."):
        node = node[part]
    return node


def render(name: str, **values) -> str:
    """Like get(), filling {placeholders}. Plain replacement (not str.format), so JSON braces are safe."""
    text = get(name if "." in name or name in ("system", "hardened_note", "classifier") else f"messages.{name}")
    for key, val in values.items():
        text = text.replace("{" + key + "}", str(val))
    return text


def tool_description(tool: str) -> str | None:
    return (_load()["tools"].get(tool) or None)


def fingerprint() -> str:
    """Changes whenever the prompt file changes (the response cache includes it in its key)."""
    _load()
    return _cache["hash"]
