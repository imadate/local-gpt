"""Settings live in backend/config.yaml (override the path with LOCAL_GPT_CONFIG).

The file is re-read whenever it changes, so edits apply to the next message without a restart.
Resolution for one model: built-in DEFAULTS < `defaults:` < every matching entry under `models:`
(in file order, so put general patterns first and specific names last).
"""

import fnmatch
import logging
import os
from pathlib import Path

import yaml

log = logging.getLogger("uvicorn.error")
PATH = Path(os.getenv("LOCAL_GPT_CONFIG") or Path(__file__).resolve().parents[2] / "config.yaml")

# Bare fallback only: the real prompt lives in config.yaml (`defaults.system_prompt`).
SYSTEM_PROMPT = "You are Local GPT, a helpful assistant."

# Per-model settings (all overridable in config.yaml).
MODEL_DEFAULTS: dict = {
    "enabled": True,
    "system_prompt": SYSTEM_PROMPT,
    "temperature": None, "top_p": None, "top_k": None, "repeat_penalty": None, "seed": None,
    "stop": None,
    "num_ctx": 8192,
    "num_predict": None,
    "keep_alive": "30m",
    "warmup": True,
    "reasoning": "on",
    "auto_think": {
        "min_chars": 300,
        "keywords": ["why", "how", "explain", "prove", "derive", "calculate", "solve", "debug", "fix",
                     "compare", "plan", "design", "algorithm", "optimize", "implement", "refactor",
                     "analyze", "step by step"],
    },
    "tools": ["web_search", "fetch_url", "run_python", "ask_user"],
    "max_steps": 8,
}
# Response cache (see cache.py). Global, not per model.
CACHE_DEFAULTS: dict = {
    "enabled": True,
    "path": "data/cache.db",              # relative to the folder holding config.yaml
    "ttl_hours": 168,
    "max_entries": 500,
    "semantic": True,                      # also match paraphrases, via an embedding model
    "embedding_model": "nomic-embed-text",  # `ollama pull nomic-embed-text`
    "similarity_threshold": 0.88,
    # Answers that used these tools go stale faster, so they expire after short_ttl_hours instead.
    "short_ttl_tools": ["web_search", "fetch_url"],
    "short_ttl_hours": 24,
    "skip_keywords": ["today", "tonight", "now", "current", "currently", "latest", "recent", "news",
                      "this week", "this month", "this year", "right now", "weather", "price", "score",
                      "time", "date"],
}
SERVER_DEFAULTS: dict = {"base_url": "http://localhost:11434", "default_model": "qwen3:8b"}

_cache: dict = {"mtime": None, "raw": {}}


def _raw() -> dict:
    try:
        mtime = PATH.stat().st_mtime
    except FileNotFoundError:
        return {}
    if mtime != _cache["mtime"]:
        try:
            data = yaml.safe_load(PATH.read_text()) or {}
            if not isinstance(data, dict):
                raise ValueError("top level must be a mapping")
            for key in ("defaults", "models"):
                if not isinstance(data.get(key) or {}, dict):
                    raise ValueError(f"`{key}` must be a mapping")
            _cache.update(mtime=mtime, raw=data)
            log.info("loaded %s", PATH)
        except Exception as e:  # keep the last good config rather than breaking a running server
            if _cache["mtime"] is None:
                raise RuntimeError(f"Invalid config {PATH}: {e}") from e
            _cache["mtime"] = mtime
            log.warning("ignoring invalid %s (%s); keeping previous settings", PATH, e)
    return _cache["raw"]


def server() -> dict:
    raw = _raw()
    out = {**SERVER_DEFAULTS, **{k: raw[k] for k in SERVER_DEFAULTS if raw.get(k) is not None}}
    out["base_url"] = str(out["base_url"]).rstrip("/").removesuffix("/v1")  # accept OpenAI-style URLs too
    return out


def cache() -> dict:
    raw = _raw().get("cache") or {}
    out = {**CACHE_DEFAULTS, **{k: v for k, v in raw.items() if k in CACHE_DEFAULTS and v is not None}}
    out["path"] = (PATH.parent / out["path"]).resolve() if not Path(out["path"]).is_absolute() else Path(out["path"])
    return out


def _matches(pattern: str, name: str) -> bool:
    # "qwen3:8b" exact, "qwen3*" glob, or "qwen3" for every tag of that model
    return fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(name.split(":")[0], pattern)


def _norm_reasoning(v) -> str:
    # YAML 1.1 turns bare on/off into booleans
    return "on" if v is True else "off" if v is False else str(v).lower()


def model_config(name: str) -> dict:
    raw = _raw()
    cfg = {**MODEL_DEFAULTS, **(raw.get("defaults") or {})}
    for pattern, overrides in (raw.get("models") or {}).items():
        if _matches(str(pattern), name):
            cfg.update(overrides or {})
    cfg["reasoning"] = _norm_reasoning(cfg["reasoning"])
    if cfg["reasoning"] not in ("on", "off", "auto"):
        log.warning("model %s: reasoning must be on|off|auto, got %r; using on", name, cfg["reasoning"])
        cfg["reasoning"] = "on"
    return cfg


def is_enabled(name: str) -> bool:
    return bool(model_config(name)["enabled"])


def default_model(available: list[str] | None = None) -> str:
    """Configured default, or the first enabled model if it is disabled / not installed."""
    want = server()["default_model"]
    if is_enabled(want) and (available is None or want in available):
        return want
    return next((m for m in available or [] if is_enabled(m)), want)
