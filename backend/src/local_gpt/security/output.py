"""Output guardrails: remove secrets (and optionally PII) from the model's answer as it streams.

Text arrives in small chunks, so a secret can be split across two of them. We therefore hold back the
last two words until more text (or the end of the answer) shows they are safe. Private-key blocks are
dropped entirely, header through footer.
"""

import re

from .. import config as settings
from . import metrics
from . import hub, leak
from .pii import _PRIVATE_KEY, redact

_LEAK = "[REDACTED:system_prompt]"
_SEP = r"""[\s.,;:()<>\-"'`*]*"""
_LEAK_RUN = re.compile(rf"{re.escape(_LEAK)}(?:{_SEP}{re.escape(_LEAK)})+")
_LEAK_LEAD = re.compile(rf"{_SEP}{re.escape(_LEAK)}")
_END_KEY = re.compile(r"-----END [A-Z ]*PRIVATE KEY-----")
# characters that keep arriving right after a redaction marker are the rest of the secret
_TAIL = re.compile(r"(\[REDACTED:[a-z_]+\])[A-Za-z0-9_\-/+=]+")


class StreamRedactor:
    def __init__(self, kind: str):
        self.kind, self.buf, self.in_key, self.count = kind, "", False, 0
        self.after_leak = False  # the last text we released ended with a leak marker
        self.ctx = ""            # raw text of the last N-1 released words, so copies are still recognised mid-way

    def _clean(self, text: str) -> str:
        cfg = settings.security()
        out, counts = redact(text, secrets=cfg["output"]["redact_secrets"])
        if cfg["pii"]["output"] == "redact":
            out, found = hub.redact_pii(out, cfg["pii"]["entities"])  # Guardrails Hub: detect_pii
            counts.update(found)
        for k, n in counts.items():
            metrics.redactions.labels(k).inc(n)
            self.count += n
        return _TAIL.sub(r"\1", out)

    def _merge(self, out: str) -> str:
        """One marker for a whole copied passage, even when it was released in several pieces."""
        out = _LEAK_RUN.sub(_LEAK, out)
        if self.after_leak and (m := _LEAK_LEAD.match(out)):
            out = out[m.end():]
        if (new := out.count(_LEAK)):
            metrics.redactions.labels("system_prompt").inc(new)
            self.count += new
        if out.strip():
            self.after_leak = out.rstrip().endswith(_LEAK)
        return out

    def feed(self, text: str) -> str:
        if not settings.security()["output"]["redact_secrets"] and settings.security()["pii"]["output"] == "off" and not leak.window():
            return text
        return self._merge(self._feed(text))

    def _feed(self, text: str) -> str:
        self.buf += text
        out = ""
        while True:
            if self.in_key:
                m = _END_KEY.search(self.buf)
                if not m:
                    self.buf = self.buf[-40:]  # keep only enough to recognise the footer
                    return out
                self.buf, self.in_key = self.buf[m.end():], False
            m = _PRIVATE_KEY.search(self.buf)
            if not m:
                break
            out += self._release(self._clean(self.buf[: m.start()])) + "[REDACTED:private_key]"
            metrics.redactions.labels("private_key").inc()
            self.count += 1
            self.buf, self.in_key = self.buf[m.end():], True
        # Redact the whole buffer first, so a pattern that spans several words (`password: value`) is matched
        # as a unit; only then decide how much is safe to release.
        self.buf = self._clean(self.buf)
        # A copied passage is recognised only when its Nth word is complete, so hold back N words (the last one
        # may still be half-typed). Without the leak check, two words are enough for the secret patterns.
        keep = max(2, leak.window() + 1)
        if settings.security()["pii"]["output"] == "redact":
            keep = max(keep, 6)  # phone numbers and the like span several words
        gaps = list(re.finditer(r"\s+", self.buf))
        if len(gaps) < keep:
            return out
        cut = gaps[-keep].end()
        dashes = self.buf.rfind("-----")  # could be the start of a private-key header still arriving
        if 0 <= dashes < cut and len(self.buf) - dashes < 45:
            cut = dashes
        out += self._release(self.buf[:cut], rest=self.buf[cut:])
        self.buf = self.buf[cut:]
        return out

    def _release(self, released: str, rest: str = "") -> str:
        """Let `released` out, minus passages copied from a protected prompt (judged with `rest` still held back)."""
        out = leak.redact_leaks(released + rest, context=self.ctx, upto=len(released))
        self.ctx = leak.context_tail(self.ctx, released)
        return out

    def flush(self) -> str:
        out = "" if self.in_key else self._release(self._clean(self.buf))
        self.buf, self.in_key, self.ctx = "", False, ""
        return self._merge(out)


def guard_stream(events, state: dict):
    """Wrap an event stream: token/reasoning text goes through a redactor; every other event first
    flushes what is buffered so ordering is preserved. state["redacted"] counts removals."""
    red = {"token": StreamRedactor("token"), "reasoning": StreamRedactor("reasoning")}
    current = None

    def flush(kinds):
        for k in kinds:
            if text := red[k].flush():
                yield {"type": k, "text": text}

    for ev in events:
        t = ev["type"]
        if t in red:
            if current and current != t:
                yield from flush([current])
            current = t
            if text := red[t].feed(ev["text"]):
                yield {"type": t, "text": text}
            continue
        yield from flush(["reasoning", "token"])
        current = None
        if t == "tool_call" and isinstance(ev.get("args"), dict):  # copied prompt text must not show up in tool code
            ev = {**ev, "args": {k: leak.redact_leaks(v) if isinstance(v, str) else v for k, v in ev["args"].items()}}
        if t == "tool_result" and settings.security()["output"]["redact_secrets"]:
            clean, counts = redact(ev["output"])
            for k, n in counts.items():
                metrics.redactions.labels(k).inc(n)
                red["token"].count += n
            ev = {**ev, "output": clean}
        state["redacted"] = sum(r.count for r in red.values())  # kept current: `done` is checked mid-stream
        yield ev
    yield from flush(["reasoning", "token"])
    state["redacted"] = sum(r.count for r in red.values())
