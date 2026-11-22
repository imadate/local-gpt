"""Security layers for Local GPT. Everything is configured under `security:` in config.yaml.

input   limits.py (size/format) -> detect.py (patterns, encodings, role spoofing) -> classifier.py (optional LLM second opinion)
tools   toolguard.py (argument + permission checks, untrusted-output wrapping), ssrf.py (safe fetching)
output  output.py (secret / PII redaction on the stream)
ops     abuse.py (strikes and temporary bans), metrics.py (Prometheus)
"""
