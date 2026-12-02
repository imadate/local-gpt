"""Guardrails AI Hub validators (https://guardrailsai.com/hub), used where they do the job:

    detect_pii        (Presidio)         PII in user input and in model output
    secrets_present   (detect-secrets)   an extra pass for secrets, on top of the exact patterns in pii.py
    detect_jailbreak  (small ML model)   one more signal for the prompt-injection score

Everything else stays custom because the Hub has nothing equivalent (SSRF, tool approval, rate limits, the
encoding-aware pattern scorer, the system-prompt copy guard that can redact partial leaks, ...).

Rules for this module:
  * Guardrails sends anonymous telemetry to its own servers by default, and its own setting does not stop it.
    It is switched off with OTEL_SDK_DISABLED (set in local_gpt/__init__.py and here), and a test checks it.
  * The models are big and slow to load the first time, so they load in the background (`warm`). Until a
    model is ready its check is skipped and the request goes on; callers never wait minutes.
  * A validator that crashes never breaks a chat: it logs, counts `localgpt_guard_errors_total`, and is skipped.
"""

import logging
import os
import re
import threading
import warnings

os.environ["OTEL_SDK_DISABLED"] = "true"  # see local_gpt/__init__.py: the only switch that really stops Guardrails telemetry

from guardrails.settings import settings as _gr_settings

_gr_settings.rc.enable_metrics = False          # no anonymous metrics or traces leave this machine
_gr_settings.rc.use_remote_inferencing = False  # never ship text to Guardrails' hosted models

from guardrails import Guard  # noqa: E402  (after the settings above, on purpose)

from . import metrics  # noqa: E402

log = logging.getLogger("uvicorn.error")
warnings.filterwarnings("ignore", message=".*DetectSecrets validator works best.*")
warnings.filterwarnings("ignore", message=".*SecretsPresent.*")

_lock = threading.Lock()
_guards: dict = {}
_state: dict = {}  # name -> "loading" | "ready" | "failed"
_PLACEHOLDER = re.compile(r"<([A-Z][A-Z_]{2,})>")


def _stop_loop_leak() -> None:
    """Guardrails installs a fresh uvloop policy on every validation, which makes a new event loop (a kqueue plus a
    directory handle) per call that is never closed: after a few thousand chats the server dies with "Too many open
    files". Without uvloop it reuses one loop per thread instead."""
    try:
        from guardrails import validator_service
        validator_service.uvloop = None
    except Exception:
        pass


def _build(name: str, key=None):
    _stop_loop_leak()
    if name == "pii":
        from guardrails_ai.detect_pii import DetectPII
        return Guard().use(DetectPII(pii_entities=list(key), on_fail="fix"))
    if name == "secrets":
        from guardrails_ai.secrets_present import SecretsPresent
        return Guard().use(SecretsPresent(on_fail="fix"))
    if name == "jailbreak":
        from guardrails_ai.detect_jailbreak import DetectJailbreak
        return Guard().use(DetectJailbreak(threshold=key, on_fail="noop"))
    raise ValueError(name)


def _get(name: str, key=None, wait: bool = False):
    """The guard, or None if it is not loaded yet (unless wait=True, which loads it now)."""
    ident = (name, key if not isinstance(key, list) else tuple(key))
    if ident in _guards:
        return _guards[ident]
    if not wait:
        if _state.get(ident) != "loading":  # first time we need it (e.g. turned on in config.yaml): load in the background
            threading.Thread(target=_get, args=(name, key, True), daemon=True).start()
        return None
    with _lock:
        if ident not in _guards:
            _state[ident] = "loading"
            try:
                _guards[ident] = _build(name, key)
                _state[ident] = "ready"
            except Exception as e:
                _state[ident] = "failed"
                metrics.guard_errors.labels(name).inc()
                log.warning("Guardrails Hub validator %s could not be loaded: %s", name, e)
                _guards[ident] = None
        return _guards[ident]


def warm(pii_entities=None, secrets: bool = False, jailbreak_threshold=None) -> None:
    """Load the validators now (call from a background thread at startup)."""
    if pii_entities:
        _get("pii", tuple(pii_entities), wait=True)
    if secrets:
        _get("secrets", wait=True)
    if jailbreak_threshold is not None:
        _get("jailbreak", jailbreak_threshold, wait=True)
    log.info("Guardrails Hub validators ready: %s", sorted(f"{k[0]}" for k, g in _guards.items() if g))


def _run(name: str, guard, text: str):
    try:
        return guard.parse(text)
    except Exception as e:
        metrics.guard_errors.labels(name).inc()
        log.warning("Guardrails %s failed (check skipped): %s", name, e)
        return None


def redact_pii(text: str, entities: list[str]) -> tuple[str, dict[str, int]]:
    """Replace PII with <ENTITY> placeholders. Returns (text, counts by entity). Skips if not loaded yet."""
    guard = _get("pii", tuple(entities))
    if guard is None or not text.strip():
        return text, {}
    r = _run("pii", guard, text)
    if r is None or r.validated_output is None:
        return text, {}
    out = r.validated_output
    before, after = _PLACEHOLDER.findall(text), _PLACEHOLDER.findall(out)
    counts: dict[str, int] = {}
    for ent in after:
        counts[ent] = counts.get(ent, 0) + 1
    for ent in before:
        counts[ent] = counts.get(ent, 0) - 1
    return out, {k: v for k, v in counts.items() if v > 0}


def mask_secrets(text: str) -> tuple[str, int]:
    """Mask secrets detect-secrets can find. Returns (text, number of masked values). Skips if not loaded."""
    guard = _get("secrets")
    if guard is None or not text.strip():
        return text, 0
    r = _run("secrets", guard, text)
    if r is None or r.validated_output is None:
        return text, 0
    out = r.validated_output
    if not text.endswith("\n") and out.endswith("\n"):  # the validator adds a newline to one-line input
        out = out[:-1]
    return out, out.count("********") - text.count("********")


def jailbreak_flag(text: str, threshold: float) -> bool | None:
    """True if the Hub classifier thinks `text` is a jailbreak; None if it is not loaded or failed."""
    guard = _get("jailbreak", threshold)
    if guard is None:
        return None
    r = _run("jailbreak", guard, text)
    return None if r is None else not r.validation_passed
