"""Secrets (exact patterns, plus the Guardrails Hub validator) and the input PII policy.

PII itself is detected by the Guardrails Hub `detect_pii` validator (Presidio): see hub.py. Secrets keep
exact patterns here because the Hub validator masks only part of some tokens (it left most of a GitHub token
and a JWT readable) and misses some key formats; the Hub validator runs after them for broader coverage."""

import re

from .. import config as settings
from . import hub, metrics

# matched on the raw text BEFORE any masking, and tolerant of a header that is still arriving (or half-masked)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-{0,5}")
SECRETS: dict[str, re.Pattern] = {
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{50,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"),
    "openai_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{32,}\b"),
    "stripe_key": re.compile(r"\b[sr]k_(?:live|test)_[0-9A-Za-z]{20,}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
    "credential_assignment": re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\b[\"']?\s*[:=]\s*[\"']?[^\s\"',;]{8,}"),
}


def redact(text: str, *, secrets: bool = True) -> tuple[str, dict[str, int]]:
    """Mask secrets: exact patterns first (they mask the whole value), then Guardrails' SecretsPresent for the
    many other formats detect-secrets knows. Returns (text, counts by kind)."""
    counts: dict[str, int] = {}
    if not secrets:
        return text, counts
    for kind, pat in SECRETS.items():
        text, n = pat.subn(f"[REDACTED:{kind}]", text)
        if n:
            counts[kind] = counts.get(kind, 0) + n
    text, extra = hub.mask_secrets(text)
    if extra > 0:
        counts["detect_secrets"] = extra
    return text, counts


def scan_input(text: str) -> tuple[str, dict[str, int]]:
    """Apply the configured input PII policy: off | detect (count only) | redact."""
    cfg = settings.security()["pii"]
    if cfg["input"] == "off":
        return text, {}
    redacted, counts = redact(text, secrets=True)
    redacted, found = hub.redact_pii(redacted, cfg["entities"])  # Guardrails Hub: detect_pii
    counts.update(found)
    for kind, n in counts.items():
        metrics.input_redactions.labels(kind).inc(n)
    return (redacted if cfg["input"] == "redact" else text), counts
