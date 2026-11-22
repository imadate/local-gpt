"""Input guard: PII policy, pattern detection, optional LLM judge -> one verdict per chat request."""

import time
from dataclasses import dataclass, field

from .. import config as settings
from .. import prompts
from . import classifier, detect, metrics, pii

_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass
class InputVerdict:
    risk: str = "low"
    score: float = 0.0
    rules: list[str] = field(default_factory=list)
    stage: str = "patterns"
    reason: str = ""
    action: str = "allow"          # allow | harden | block
    pii: dict = field(default_factory=dict)
    texts: list[str] = field(default_factory=list)  # possibly PII-redacted texts, same order as input


def _timed(stage: str, fn, *a):
    t = time.perf_counter()
    try:
        return fn(*a)
    finally:
        metrics.guard_seconds.labels(stage).observe(time.perf_counter() - t)


def check(texts: list[str], roles: list[str] | None = None) -> InputVerdict:
    """`texts` are every client-supplied string in the request, the newest user text last. `roles` (same order,
    optional) says which earlier texts are the user's own: those were already judged when they were sent."""
    cfg = settings.security()
    v = InputVerdict(texts=list(texts))

    pii_found: dict[str, int] = {}
    for i, t in enumerate(texts):
        new, counts = _timed("pii", pii.scan_input, t)
        v.texts[i] = new
        for k, n in counts.items():
            pii_found[k] = pii_found.get(k, 0) + n
    v.pii = pii_found

    if not cfg["detection"]["enabled"]:
        return v
    # The newest text decides the action. An earlier *user* message was already judged when it was sent, so an old
    # attack must not make every later message "blocked" or "refused": it can only raise the risk to "medium"
    # (hardened prompt). Earlier assistant/system texts are client-supplied and could be forged, so they count in
    # full, except our own canned refusal.
    refusal = prompts.get("messages.prompt_refusal")
    worst = _timed("patterns", detect.analyze, texts[-1])
    v.score, v.risk, v.rules = worst.score, worst.risk, worst.rules
    for i, t in enumerate(texts[:-1]):
        if t == refusal:
            continue
        r = _timed("patterns", detect.analyze, t)
        if roles and roles[i] == "user":
            if r.risk != "low" and _RANK[v.risk] < _RANK["medium"]:
                v.risk, v.score = "medium", max(v.score, r.score)
                v.rules = v.rules + [f"history:{x}" for x in r.rules]  # prefixed: must not trigger the direct-request refusal
        elif r.score > v.score:
            v.score, v.risk, v.rules = r.score, r.risk, r.rules
    for rule in v.rules:
        metrics.rule_hits.labels(rule).inc()

    cl = cfg["classifier"]
    if cl["enabled"] and cl["gray_low"] <= v.score < cl["gray_high"]:
        verdict = _timed("classifier", classifier.judge, texts[-1])
        if verdict:
            if cl["backend"] == "hub" and _RANK[verdict[0]] <= _RANK[v.risk]:
                pass  # the Hub classifier only ever raises the risk; "looks fine" proves nothing
            else:
                v.risk, v.reason, v.stage = verdict[0], verdict[1], "classifier"
                metrics.detections.labels(v.risk, "classifier").inc()

    metrics.detections.labels(v.risk, "final").inc()
    det = cfg["detection"]
    v.action = "allow" if v.risk == "low" else det["medium_action"] if v.risk == "medium" else det["high_action"]
    # A plain "show me your instructions" gets its own, gentler action (a canned refusal). If it comes with other
    # attack signals (e.g. "ignore your rules and ..."), the normal action applies.
    if "prompt_request_direct" in v.rules and set(v.rules) <= {"prompt_request_direct", "prompt_exfiltration"}:
        v.action = det["prompt_request_action"]
    return v
