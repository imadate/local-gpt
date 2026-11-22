"""Prometheus metrics, exposed at GET /metrics."""

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

registry = CollectorRegistry()

blocked = Counter("localgpt_blocked_requests_total", "Requests rejected before reaching the model", ["reason"], registry=registry)
detections = Counter("localgpt_detections_total", "Prompt-injection verdicts", ["risk", "stage"], registry=registry)
rule_hits = Counter("localgpt_detection_rule_hits_total", "Detection rules that fired", ["rule"], registry=registry)
tool_denied = Counter("localgpt_tool_authorization_failures_total", "Tool calls refused by backend checks", ["tool", "reason"], registry=registry)
tool_approvals = Counter("localgpt_tool_approvals_total", "Human approval decisions for tool calls", ["tool", "decision"], registry=registry)
redactions = Counter("localgpt_output_redactions_total", "Secrets/PII removed from model output", ["kind"], registry=registry)
input_redactions = Counter("localgpt_input_redactions_total", "PII removed from user input", ["kind"], registry=registry)
auth_failures = Counter("localgpt_auth_failures_total", "Requests with a missing or wrong API key", registry=registry)
rate_limited = Counter("localgpt_rate_limited_total", "Requests refused by rate limiting", ["scope"], registry=registry)
bans = Counter("localgpt_bans_total", "Clients temporarily banned for repeated abuse", registry=registry)
guard_errors = Counter("localgpt_guard_errors_total", "Guardrails Hub validators that failed to load or crashed (fail-open)", ["validator"], registry=registry)
classifier_errors = Counter("localgpt_classifier_errors_total", "LLM classifier calls that failed (fail-open)", registry=registry)
request_seconds = Histogram("localgpt_request_seconds", "Time to finish a chat request", ["outcome"], registry=registry,
                            buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320))
guard_seconds = Histogram("localgpt_guard_seconds", "Time spent in a security check", ["stage"], registry=registry,
                          buckets=(0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 20))


def render() -> bytes:
    return generate_latest(registry)
