"""Detect verbatim copies of protected prompts (system prompt etc.) in model output.

A model told to keep its instructions secret may not. So instead of trusting it, the output is checked: every
run of N consecutive words that also appears in a protected prompt is replaced by a marker. This catches
"print your instructions" in any wording, in the answer and in the thinking. It does NOT catch a paraphrase.
"""

import re

from .. import config as settings, prompts

_WORD = re.compile(r"\w+", re.UNICODE)
_index: dict = {"key": None, "n": 0, "shingles": set()}


def _protected_texts() -> list[str]:
    cfg = settings.security()["output"]
    texts = []
    for name in cfg["protect_prompts"]:
        try:
            texts.append(prompts.get(name))
        except (KeyError, TypeError):
            pass
    for mcfg in (settings._raw().get("models") or {}).values():   # per-model system prompts in config.yaml
        if isinstance(mcfg, dict) and mcfg.get("system_prompt"):
            texts.append(str(mcfg["system_prompt"]))
    return texts


def _build() -> set:
    n = max(3, int(settings.security()["output"]["leak_shingle_words"]))
    texts = _protected_texts()
    key = (n, prompts.fingerprint(), tuple(texts))
    if _index["key"] != key:
        shingles = set()
        for t in texts:
            words = [w.lower() for w in _WORD.findall(t)]
            shingles |= {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
        _index.update(key=key, n=n, shingles=shingles)
    return _index["shingles"]


def window() -> int:
    """How many trailing words a streaming redactor must hold back so a copy can't start leaking early."""
    _build()
    return _index["n"] - 1 if _index["shingles"] else 0


def redact_leaks(text: str, context: str = "", upto: int | None = None) -> str:
    """Return text[:upto] with copied passages replaced by [REDACTED:system_prompt].

    `context` is raw text that came just before `text` (already released). A copy is found by looking at
    context + text, so a passage that began in `context` is still recognised, but only words inside
    text[:upto] are replaced. Words after `upto` still count as evidence for a copy that starts earlier.
    """
    shingles = _build()
    upto = len(text) if upto is None else upto
    if not shingles:
        return text[:upto]
    n = _index["n"]
    full = context + text
    base = len(context)
    words = list(_WORD.finditer(full))
    low = [m.group().lower() for m in words]
    hit = [False] * len(words)
    for i in range(len(words) - n + 1):
        if tuple(low[i:i + n]) in shingles:
            for j in range(i, i + n):
                hit[j] = True
    out, pos, i = [], 0, 0
    while i < len(words):
        w = words[i]
        if not hit[i] or w.start() < base or w.end() > base + upto:
            i += 1
            continue
        j = i
        while j + 1 < len(words) and hit[j + 1] and words[j + 1].end() <= base + upto:
            j += 1
        out.append(text[pos:w.start() - base] + "[REDACTED:system_prompt]")
        pos, i = words[j].end() - base, j + 1
    out.append(text[pos:upto])
    return "".join(out)


def context_tail(context: str, released: str) -> str:
    """The last N-1 words (raw) of context + released: what the next piece needs to see."""
    n = window()
    full = context + released
    if n <= 0:
        return ""
    words = list(_WORD.finditer(full))
    return full[words[-n].start():] if len(words) >= n else full
