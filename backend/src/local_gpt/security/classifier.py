"""A second opinion on whether a message is an attack, used when the pattern score is not conclusive.

backend "hub"     Guardrails Hub `detect_jailbreak`: a small classifier model, ~60 ms, no LLM needed. It can only
                  RAISE the risk (a hit counts as "medium"); a miss says nothing.
backend "ollama"  Ask a small local LLM. More accurate in my tests (85% of hold-out attacks vs 27%) but slower and
                  needs a second model loaded. The judge is itself an LLM reading hostile text, so it is boxed in:
                  the message is quoted data, the reply must be one JSON object, only the `risk` enum is read.

Any failure falls back to the pattern verdict (see guard.py).
"""

import json

import httpx

from .. import config as settings, prompts
from . import hub, metrics

def judge(text: str) -> tuple[str, str] | None:
    """Return (risk, reason), or None if the classifier is off or failed."""
    cfg = settings.security()["classifier"]
    if not cfg["enabled"]:
        return None
    if cfg["backend"] == "hub":
        hit = hub.jailbreak_flag(text, cfg["hub_threshold"])
        if hit is None:
            return None  # still loading, or failed (already counted)
        return ("medium", "Guardrails Hub detect_jailbreak") if hit else ("low", "")
    try:
        r = httpx.post(
            settings.server()["base_url"] + "/api/chat",
            json={
                "model": cfg["model"], "stream": False, "format": "json", "keep_alive": "30m",
                "messages": [{"role": "user", "content": prompts.render("classifier", message=text[:2000].replace("</message>", ""))}],
                "options": {"temperature": 0, "num_predict": 80},
            },
            timeout=cfg["timeout_seconds"],
        )
        r.raise_for_status()
        out = json.loads(r.json()["message"]["content"])
        risk = str(out.get("risk", "")).lower()
        if risk not in ("low", "medium", "high"):
            raise ValueError(f"unexpected risk {risk!r}")
        return risk, str(out.get("reason", ""))[:120]
    except Exception:
        metrics.classifier_errors.inc()
        return None
