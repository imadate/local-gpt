import os

# Guardrails AI ships anonymous "metrics" (validator names, timings ...) to its own AWS endpoint, and its own
# `enable_metrics = False` setting does NOT stop that in the version we use (verified: spans were still exported).
# The OpenTelemetry SDK's global kill switch does. It must be set before anything imports guardrails.
os.environ["OTEL_SDK_DISABLED"] = "true"

import os


def main() -> None:
    import uvicorn

    uvicorn.run("local_gpt.server:app", host="127.0.0.1", port=int(os.getenv("LOCAL_GPT_PORT", "8787")))
