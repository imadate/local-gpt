"""Langfuse tracing: one trace per chat turn with the model calls, tool calls, latency and token counts.

Self-hosted dashboard: `docker compose up -d` in monitoring/langfuse (http://localhost:3300). Off unless
`langfuse.enabled: true` in config.yaml. Texts are masked with the same secret patterns as the output guard
before they leave this process; `capture_content: false` sends no text at all.
"""

import logging
import os

from . import config as settings

log = logging.getLogger("uvicorn.error")
_state: dict = {"client": None, "key": None, "failed": False}


def _mask(data, **_):
    from .security.pii import redact
    if isinstance(data, str):
        return redact(data)[0]
    if isinstance(data, dict):
        return {k: _mask(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_mask(v) for v in data]
    return data


def _client(c: dict):
    key = (c["host"], c["public_key"], c["secret_key"], c["capture_content"])
    if _state["key"] == key:
        return _state["client"]
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    # Our own tracer provider: the global OpenTelemetry switch is off (it silences Guardrails' telemetry), so we
    # build this one with that switch lifted for the moment of creation only.
    saved = os.environ.pop("OTEL_SDK_DISABLED", None)
    try:
        provider = TracerProvider()
    finally:
        if saved is not None:
            os.environ["OTEL_SDK_DISABLED"] = saved
    mask = (lambda data, **_: "[not captured]") if not c["capture_content"] else _mask
    client = Langfuse(public_key=c["public_key"], secret_key=c["secret_key"], host=c["host"],
                      tracer_provider=provider, mask=mask)
    _state.update(client=client, key=key, failed=False)
    return client


def callbacks(session_id: str, model: str) -> tuple[list, dict]:
    """(LangChain callbacks, extra run metadata) for one chat turn; ([], {}) when tracing is off or broken."""
    c = settings.langfuse()
    if not c["enabled"]:
        return [], {}
    try:
        _client(c)
        from langfuse.langchain import CallbackHandler
        return [CallbackHandler(public_key=c["public_key"])], {
            "langfuse_session_id": session_id, "langfuse_tags": ["local-gpt", model]}
    except Exception as e:  # tracing must never break chatting
        if not _state["failed"]:
            log.warning("Langfuse tracing disabled: %s", e)
            _state["failed"] = True
        return [], {}


def flush() -> None:
    if _state["client"] is not None:
        try:
            _state["client"].flush()
        except Exception:
            pass
