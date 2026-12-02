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

# Per-model settings (all overridable in config.yaml).
MODEL_DEFAULTS: dict = {
    "enabled": True,
    "system_prompt": None,           # None = use `system` from prompts.yaml; set text here to override per model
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
    "tools": ["web_search", "fetch_url", "run_python", "ask_user", "current_datetime", "date_difference"],
    "max_steps": 8,
    # Small models often answer "I have no real-time data" instead of searching. When the newest user message contains
    # one of these words and web_search is enabled, the first step is a web_search (done by the app, not the model).
    "force_search_keywords": ["right now", "today", "tonight", "currently", "latest", "news", "this week", "weather",
                              "live score", "stock price", "current price", "whereabouts"],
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
# Security (see local_gpt/security/). Global, not per model. Merged key by key with config.yaml.
SECURITY_DEFAULTS: dict = {
    "limits": {                      # request validation
        "max_body_bytes": 262144,    # whole HTTP body
        "max_messages": 60,
        "max_message_chars": 12000,
        "max_input_tokens": 6000,    # rough estimate: characters / 4
        "max_output_tokens": 6144,   # hard cap on tokens generated per model call (thinking included)
    },
    "auth": {"api_keys": {}},        # {name: key}; empty = no auth (fine on 127.0.0.1 only)
    "rate_limit": {
        "enabled": True,
        "storage_uri": "memory://",  # "redis://localhost:6379" to share limits across processes/restarts
        "per_ip": "60/minute",
        "per_user": "30/minute",     # keyed by API-key name when auth is on, else same as per-IP
        "warmup": "10/minute",
        "strikes": 5,                # this many blocked requests within strike_window_seconds ...
        "strike_window_seconds": 300,
        "ban_seconds": 600,          # ... and the client is refused outright for this long
    },
    "detection": {
        "enabled": True,
        "medium_threshold": 0.35,
        "high_threshold": 0.70,
        "medium_action": "harden",   # allow | harden (tell the model to distrust the message) | block
        "high_action": "block",      # allow | block
        "prompt_request_action": "refuse",  # direct "show me your system prompt": refuse | block | harden | allow
    },
    "classifier": {                  # a second opinion on whether a message is an attack
        "enabled": True,
        "backend": "hub",            # hub = Guardrails Hub detect_jailbreak | ollama = ask a small local LLM
        "hub_threshold": 0.81,       # hub: LOWER = more sensitive. 0.81 = few false alarms; below ~0.75 it flags a lot
        "model": "qwen3:4b-instruct-2507-q4_K_M",   # ollama backend only
        "gray_low": 0.0,
        "gray_high": 0.70,
        "timeout_seconds": 20,
    },
    "pii": {
        "input": "off",              # off | detect | redact
        "output": "off",             # off | redact
        "entities": ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IN_AADHAAR"],   # Presidio entity names
    },
    "output": {
        "redact_secrets": True,
        # Verbatim copies of these prompts (prompts.yaml names) are removed from answers AND thinking.
        "protect_prompts": ["system", "hardened_note", "messages.untrusted_notice"],
        "leak_shingle_words": 6,     # a run of this many consecutive words copied from a protected prompt is redacted
    },
    "tools": {
        "require_approval": [],   # asks you to approve each call before it runs
        "max_arg_chars": 8000,
        "max_query_chars": 400,
        "max_code_chars": 6000,
        "max_results_cap": 10,
        "fetch": {
            "allow_domains": [],     # empty = any public host
            "deny_domains": [],
            "max_bytes": 2000000,
            "max_redirects": 5,
            "timeout_seconds": 15,
        },
    },
    "metrics": {"enabled": True},    # GET /metrics (Prometheus)
}
SERVER_DEFAULTS: dict = {"base_url": "http://localhost:11434", "default_model": "qwen3:8b",
                         "request_timeout_seconds": 120,
                         "default_timezone": "Asia/Kolkata"}  # used by the date/time tool when the user names no zone  # max silence while waiting for the model (stuck runner -> clear error)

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


LANGFUSE_DEFAULTS: dict = {
    "enabled": False,
    "host": "http://localhost:3300",
    "public_key": "pk-lf-local-gpt",     # the keys the bundled docker-compose creates; env LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY win
    "secret_key": "sk-lf-local-gpt",
    "capture_content": True,             # False = send only timings, token counts and tool names, not the text
}


def langfuse() -> dict:
    raw = _raw().get("langfuse") or {}
    out = {**LANGFUSE_DEFAULTS, **{k: v for k, v in raw.items() if k in LANGFUSE_DEFAULTS and v is not None}}
    out["public_key"] = os.getenv("LANGFUSE_PUBLIC_KEY") or out["public_key"]
    out["secret_key"] = os.getenv("LANGFUSE_SECRET_KEY") or out["secret_key"]
    return out


def cache() -> dict:
    raw = _raw().get("cache") or {}
    out = {**CACHE_DEFAULTS, **{k: v for k, v in raw.items() if k in CACHE_DEFAULTS and v is not None}}
    out["path"] = (PATH.parent / out["path"]).resolve() if not Path(out["path"]).is_absolute() else Path(out["path"])
    return out


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "api_keys" else v
    return out


def security() -> dict:
    return _merge(SECURITY_DEFAULTS, _raw().get("security") or {})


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
