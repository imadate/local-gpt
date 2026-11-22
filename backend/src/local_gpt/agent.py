"""The harness: a tool-calling loop around an OpenAI-compatible model (Ollama by default)."""

import json
import os
from collections.abc import Iterator

from openai import OpenAI

from .tools import REGISTRY, SCHEMAS

BASE_URL = os.getenv("LOCAL_GPT_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("LOCAL_GPT_MODEL", "qwen3:8b")
MAX_STEPS = int(os.getenv("LOCAL_GPT_MAX_STEPS", "8"))

SYSTEM = (
    "You are Local GPT, a helpful assistant with tools. Think step by step. "
    "Use web_search/fetch_url for anything current or uncertain, and run_python for "
    "math, data, or verifying code. Cite sources by URL when you use the web. "
    "Format answers in Markdown."
)

client = OpenAI(base_url=BASE_URL, api_key="local")


def run_tool(name: str, args: dict) -> str:
    fn = REGISTRY.get(name)
    if not fn:
        return f"Error: unknown tool {name}"
    try:
        return fn(**args)
    except Exception as e:  # tool errors go back to the model so it can recover
        return f"Error: {type(e).__name__}: {e}"


def run_agent(messages: list[dict], model: str | None = None) -> Iterator[dict]:
    """Yield events: reasoning | token | tool_call | tool_result | done."""
    convo = [{"role": "system", "content": SYSTEM}, *messages]

    for _ in range(MAX_STEPS):
        stream = client.chat.completions.create(
            model=model or MODEL, messages=convo, tools=SCHEMAS, stream=True
        )
        text, calls = "", {}
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            thought = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
            if thought:
                yield {"type": "reasoning", "text": thought}
            if delta.content:
                text += delta.content
                yield {"type": "token", "text": delta.content}
            for tc in delta.tool_calls or []:
                c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                c["id"] = tc.id or c["id"]
                if tc.function:
                    c["name"] = tc.function.name or c["name"]
                    c["args"] += tc.function.arguments or ""

        if not calls:
            break

        ordered = [calls[i] for i in sorted(calls)]
        convo.append({
            "role": "assistant", "content": text,
            "tool_calls": [{"id": c["id"] or f"call_{i}", "type": "function",
                            "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                           for i, c in enumerate(ordered)],
        })
        for i, c in enumerate(ordered):
            cid = c["id"] or f"call_{i}"
            try:
                args = json.loads(c["args"] or "{}")
            except json.JSONDecodeError:
                args = {}
            yield {"type": "tool_call", "id": cid, "name": c["name"], "args": args}
            output = run_tool(c["name"], args)
            yield {"type": "tool_result", "id": cid, "output": output}
            convo.append({"role": "tool", "tool_call_id": cid, "content": output})

    yield {"type": "done"}
