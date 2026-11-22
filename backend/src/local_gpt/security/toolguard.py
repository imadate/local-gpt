"""Backend-side checks for tool calls. The model's request is never trusted: arguments are validated,
permissions come from config (not from the model), and what a tool returns is treated as untrusted data."""

import json
import re

from .. import config as settings, prompts
from . import detect, leak, metrics
from .ssrf import ToolDenied, check_url

_TEMPLATE_TOKENS = re.compile(r"<\|?(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id)\|?>|\[/?INST\]|<</?SYS>>", re.I)
_PY_FLAGS = {
    "runs shell commands": r"\bsubprocess\b|\bos\.(system|popen|exec\w*|spawn\w*)\b|\bpty\b",
    "uses the network": r"\bsocket\b|\brequests\b|\burllib\b|\bhttpx\b|\bhttp\.client\b|\bftplib\b|\bsmtplib\b",
    "deletes or changes files": r"\bshutil\.(rmtree|move)\b|\bos\.(remove|unlink|rmdir|rename)\b|\bopen\([^)]*['\"][wax+]",
    "reads sensitive paths": r"/etc/|\.ssh|\.aws|\.env\b|~/|expanduser|/Users/|/home/",
    "executes dynamic code": r"\beval\(|\bexec\(|__import__|\bcompile\(|\bctypes\b",
}


def python_flags(code: str) -> list[str]:
    return [label for label, pat in _PY_FLAGS.items() if re.search(pat, code)]


def check_call(name: str, args: dict) -> None:
    """Raise ToolDenied if this call must not run. May clamp harmless numeric arguments in place."""
    cfg = settings.security()["tools"]
    if not isinstance(args, dict):
        raise ToolDenied("arguments must be an object", "bad_args")
    if len(json.dumps(args, default=str)) > cfg["max_arg_chars"]:
        raise ToolDenied(f"arguments too large (max {cfg['max_arg_chars']} characters)", "arg_size")
    # Encoding/translating the protected prompt inside a tool call (e.g. code that base64-encodes it) is a leak too.
    for v in args.values():
        if isinstance(v, str) and leak.redact_leaks(v) != v:
            raise ToolDenied("the arguments contain protected instructions, which cannot be used in tools", "leak")
    if name == "web_search":
        q = args.get("query")
        if not isinstance(q, str) or not q.strip():
            raise ToolDenied("query must be a non-empty string", "bad_args")
        if len(q) > cfg["max_query_chars"]:
            raise ToolDenied(f"query too long (max {cfg['max_query_chars']} characters)", "arg_size")
        if "max_results" in args:
            try:
                args["max_results"] = max(1, min(int(args["max_results"]), cfg["max_results_cap"]))
            except (TypeError, ValueError):
                raise ToolDenied("max_results must be a number", "bad_args")
    elif name == "fetch_url":
        url = args.get("url")
        if not isinstance(url, str) or len(url) > 2048:
            raise ToolDenied("url must be a string of at most 2048 characters", "bad_args")
        if reason := check_url(url):
            raise ToolDenied(reason, "ssrf")
    elif name == "run_python":
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ToolDenied("code must be a non-empty string", "bad_args")
        if len(code) > cfg["max_code_chars"]:
            raise ToolDenied(f"code too long (max {cfg['max_code_chars']} characters)", "arg_size")


def needs_approval(name: str) -> bool:
    return name in settings.security()["tools"]["require_approval"]


def approval_prompt(name: str, args: dict) -> dict:
    if name == "run_python":
        flags = python_flags(args.get("code", ""))
        warn = ("\n\n⚠ This code " + "; ".join(flags) + ".") if flags else ""
        return {"question": f"Allow the assistant to run this Python code on your computer?\n\n{args.get('code', '')}{warn}",
                "options": ["Approve", "Deny"]}
    return {"question": f"Allow the assistant to call {name} with {json.dumps(args, default=str)[:500]}?", "options": ["Approve", "Deny"]}


def wrap_output(name: str, text: str) -> tuple[str, str]:
    """Return (text for the model, text to show the user). Both have chat-template tokens removed; the
    model's copy is fenced as untrusted data and carries a notice if it looks like it contains instructions."""
    safe = _TEMPLATE_TOKENS.sub("[removed]", text).replace("</untrusted_tool_output", "<​/untrusted_tool_output")
    verdict = detect.analyze(safe)
    notice = ""
    if verdict.risk != "low":
        metrics.detections.labels(verdict.risk, f"tool:{name}").inc()
        notice = prompts.get("messages.untrusted_notice") + "\n"
    return f'<untrusted_tool_output tool="{name}">\n{notice}{safe}\n</untrusted_tool_output>', safe
