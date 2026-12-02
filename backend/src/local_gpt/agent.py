"""The harness: a LangGraph agent (model <-> tools loop) with human-in-the-loop clarification.

The model may call `ask_user`; that pauses the graph via `interrupt()` until the user answers,
then the run resumes from its checkpoint.
"""

import logging
import re
import time
import uuid
from functools import lru_cache
from collections.abc import Iterator

import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.types import Command, interrupt

from . import cache, config as settings, observability, prompts
from .security import metrics, toolguard
from .security.output import guard_stream
from .security.ssrf import ToolDenied
from .tools import BY_NAME, TOOLS

log = logging.getLogger("uvicorn.error")
_MATH = r"[\d][\d\s]*[-+*/^=][\s\d]|```"


@lru_cache(maxsize=16)
def _hard_pattern(keywords: tuple[str, ...]) -> re.Pattern:
    words = "|".join(re.escape(k) for k in keywords)
    return re.compile(rf"\b({words})\b|{_MATH}" if words else _MATH, re.I)


def should_think(messages: list, cfg: dict) -> bool:
    """reasoning=auto: think on hard questions, skip it on small talk and when just summarising
    tool results (the evidence is already in context)."""
    if cfg["reasoning"] != "auto":
        return cfg["reasoning"] == "on"
    last = messages[-1]
    if isinstance(last, ToolMessage) and last.name != "ask_user":
        return False
    text = next((m.content for m in reversed(messages) if isinstance(m, HumanMessage)), "")
    auto = cfg["auto_think"]
    return isinstance(text, str) and (
        len(text) > auto["min_chars"] or bool(_hard_pattern(tuple(auto["keywords"])).search(text))
    )


@lru_cache(maxsize=32)
def _capabilities(base_url: str, model: str) -> tuple[bool, bool]:
    """(supports thinking, thinking can be switched off) according to Ollama."""
    try:
        d = httpx.post(base_url + "/api/show", json={"model": model}, timeout=5).json()
    except Exception:
        return False, False
    # Switchable models emit an empty <think></think> block when think=false (`not $.Think` in the
    # template); thinking-only builds (e.g. the current qwen3:4b) always open <think> and ignore it.
    return "thinking" in d.get("capabilities", []), "not $.Think" in d.get("template", "")


def reasoning_for(model: str, messages: list, cfg: dict) -> bool | None:
    """langchain-ollama only splits thinking from the answer when reasoning=True; otherwise it leaks
    into the reply as <think> text. So only turn it off for models that can really be switched off."""
    thinks, switchable = _capabilities(settings.server()["base_url"], model)
    if not thinks:
        return None  # sending think=true to a non-thinking model is an error
    return should_think(messages, cfg) if switchable else True


_SAMPLING = ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "stop", "num_ctx", "num_predict")


@lru_cache(maxsize=32)
def _chat_ollama(model: str, base_url: str, reasoning: bool | None, keep_alive: str, options: tuple) -> ChatOllama:
    """One client per distinct setting, reused across requests. Building a ChatOllama per request opened new HTTP
    clients (and file handles) that were never closed, until the server ran out of them ("Too many open files")."""
    t = float(settings.server()["request_timeout_seconds"])
    return ChatOllama(model=model, base_url=base_url, reasoning=reasoning, keep_alive=keep_alive,
                      client_kwargs={"timeout": httpx.Timeout(connect=5, read=t, write=30, pool=30)}, **dict(options))


def build_llm(model: str, cfg: dict, reasoning: bool | None, **override):
    options = {k: cfg[k] for k in _SAMPLING if cfg.get(k) is not None} | override
    cap = settings.security()["limits"]["max_output_tokens"]  # hard ceiling per model call (thinking included)
    options["num_predict"] = min(options.get("num_predict") or cap, cap)
    llm = _chat_ollama(model, settings.server()["base_url"], reasoning, cfg["keep_alive"],
                       tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in options.items())))
    # descriptions come from prompts.yaml; the docstrings in tools/ are only developer notes
    tools = [t.model_copy(update={"description": prompts.tool_description(t.name) or t.description})
             for t in TOOLS if t.name in cfg["tools"]]
    return llm.bind_tools(tools) if tools else llm


def system_prompt(cfg: dict) -> str:
    return (cfg["system_prompt"] or prompts.get("system")) + prompts.get("messages.identity")


_TIME_QUESTION = re.compile(
    r"\b(what('?s| is| was)? (the )?(current )?(time|date|day)\b|(current|todays?|today's) (time|date)\b|"
    r"what time\b|time (is it|now|right now)|what day (is|of)|which day|today'?s date|date today|"
    r"what('s| is) the (date|time))", re.I)


def _forced_search(messages: list, cfg: dict) -> AIMessage | None:
    """First step of a turn about something current: search the web ourselves instead of trusting a small model to."""
    words = cfg.get("force_search_keywords") or []
    last = messages[-1] if messages else None
    if "current_datetime" in cfg["tools"] and isinstance(last, HumanMessage) and isinstance(last.content, str) \
            and _TIME_QUESTION.search(last.content):
        from .tools import clock
        args = {"timezone": clock.zone_in(last.content)} if clock.zone_in(last.content) else {}
        call = {"name": "current_datetime", "args": args, "id": f"forced-{uuid.uuid4().hex[:12]}", "type": "tool_call"}
        return AIMessage(content="", tool_calls=[call])
    if "web_search" not in cfg["tools"] or not words or not isinstance(last, HumanMessage) or not isinstance(last.content, str):
        return None
    if not re.search(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", last.content, re.I):
        return None
    query = re.sub(r"\s+", " ", last.content).strip()[:300]
    call = {"name": "web_search", "args": {"query": query}, "id": f"forced-{uuid.uuid4().hex[:12]}", "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def _invoke(llm, messages: list) -> AIMessage:
    """One model call that survives the usual hiccups: a refused connection is retried (Ollama restarting), and an
    answer with no text and no tool call is retried once, then replaced by a polite request to rephrase."""
    down = empty = 0
    while True:
        try:
            msg = llm.invoke(messages)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            down += 1
            if down > 2:
                raise
            log.warning("model server not reachable, retrying (%d/2)", down)
            time.sleep(1.5 * down)
            continue
        if isinstance(msg, AIMessage) and not msg.tool_calls and not _text(msg).strip():
            empty += 1
            log.warning("model returned an empty answer (attempt %d)", empty)
            if empty < 2:
                continue
            return AIMessage(content=prompts.get("messages.empty_answer"))
        return msg


def _text(msg) -> str:
    return msg.content if isinstance(msg.content, str) else "".join(p.get("text", "") for p in msg.content if isinstance(p, dict))


def agent_node(state: MessagesState, config: RunnableConfig) -> dict:
    model = config["configurable"].get("model") or settings.default_model()
    cfg = settings.model_config(model)
    if (forced := _forced_search(state["messages"], cfg)):
        return {"messages": [forced]}
    llm = build_llm(model, cfg, reasoning_for(model, state["messages"], cfg))
    system = system_prompt(cfg)
    if config["configurable"].get("hardened"):  # the input guard found the user's message suspicious
        system += prompts.get("hardened_note")
    return {"messages": [_invoke(llm, [SystemMessage(system), *state["messages"]])]}


def warm_up(model: str) -> None:
    """Load the model and evaluate the static prefix (system prompt + tool schemas) ahead of time, so
    the first real message reuses Ollama's KV cache instead of recomputing ~500 tokens. Must use the
    same options and prompt prefix as real requests; otherwise the cache (or the loaded runner) won't match."""
    cfg = settings.model_config(model)
    if not cfg["enabled"] or not cfg["warmup"]:
        return
    hello = [HumanMessage("hi")]
    try:
        build_llm(model, cfg, reasoning_for(model, hello, cfg), num_predict=1).invoke(
            [SystemMessage(system_prompt(cfg)), *hello]
        )
        log.info("warmed up %s", model)
    except Exception as e:  # best effort only
        log.warning("warm-up of %s failed: %s", model, e)


def tools_node(state: MessagesState, config: RunnableConfig) -> dict:
    allowed = settings.model_config(config["configurable"].get("model") or settings.default_model())["tools"]
    calls = state["messages"][-1].tool_calls
    # Order matters because a resumed node re-runs from the top: (1) questions, (2) approvals, (3) execution.
    # Nothing with side effects may run before an interrupt, or it would run twice.
    ordered = sorted(calls, key=lambda c: c["name"] != "ask_user")
    results: dict[str, tuple[str, str]] = {}  # call id -> (text for the model, text for the user)

    def deny(c, reason: str, code: str):
        metrics.tool_denied.labels(c["name"], code).inc()
        msg = prompts.render("tool_blocked", reason=reason)
        results[c["id"]] = (msg, msg)

    runnable = []
    for c in ordered:
        if c["name"] not in allowed or c["name"] not in BY_NAME:
            deny(c, prompts.render("tool_unavailable", tool=c["name"]), "not_allowed")
        elif c["name"] == "ask_user":
            runnable.append(c)
        else:
            try:
                toolguard.check_call(c["name"], c["args"])
                runnable.append(c)
            except ToolDenied as e:
                deny(c, str(e), e.code)

    for c in runnable:  # (1) questions first: what you answer may change what you are asked to approve
        if c["name"] == "ask_user":
            raw = str(BY_NAME["ask_user"].invoke(c["args"]))
            results[c["id"]] = (raw, raw)
    runnable = [c for c in runnable if c["name"] != "ask_user"]

    approved = {}
    for c in runnable:  # (2) approvals
        if toolguard.needs_approval(c["name"]):
            answer = interrupt(toolguard.approval_prompt(c["name"], c["args"]))
            approved[c["id"]] = str(answer).strip().lower() == "approve"
            metrics.tool_approvals.labels(c["name"], "approved" if approved[c["id"]] else "denied").inc()

    for c in runnable:  # (3) only now does anything with side effects run
        if approved.get(c["id"]) is False:
            results[c["id"]] = (prompts.get("messages.tool_denied_by_user"),) * 2
            continue
        try:
            raw = str(BY_NAME[c["name"]].invoke(c["args"]))
        except GraphBubbleUp:
            raise  # an interrupt, not a failure
        except ToolDenied as e:
            deny(c, str(e), e.code)
            continue
        except Exception as e:  # tool errors go back to the model so it can recover
            raw = f"Error: {type(e).__name__}: {e}"
        results[c["id"]] = toolguard.wrap_output(c["name"], raw)

    return {"messages": [
        ToolMessage(content=results[c["id"]][0], artifact=results[c["id"]][1], tool_call_id=c["id"], name=c["name"])
        for c in calls
    ]}


_builder = StateGraph(MessagesState)
_builder.add_node("agent", agent_node)
_builder.add_node("tools", tools_node)
_builder.add_edge(START, "agent")
_builder.add_conditional_edges("agent", tools_condition)
_builder.add_edge("tools", "agent")
graph = _builder.compile(checkpointer=MemorySaver())


class ThinkSplitter:
    """Moves <think>…</think> text out of the reply stream. Some Qwen3 builds leak their reasoning
    into `content` (sometimes with the opening tag missing), which the UI would show as the answer.

    feed() returns (kind, text) pairs: "token" | "reasoning" | "think_close". `think_close` means
    "a </think> arrived with no opener: the text streamed so far in this reply was really thinking".
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf, self.thinking = "", False

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            kind = "reasoning" if self.thinking else "token"
            tags = (self.CLOSE,) if self.thinking else (self.OPEN, self.CLOSE)
            hits = [(i, t) for t in tags if (i := self.buf.find(t)) >= 0]
            if hits:
                i, tag = min(hits)
                if i:
                    out.append((kind, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                if tag == self.OPEN:
                    self.thinking = True
                elif self.thinking:
                    self.thinking = False
                else:
                    out.append(("think_close", ""))
                continue
            # hold back a possible partial tag at the end until the next chunk completes it
            hold = max((k for t in tags for k in range(1, len(t)) if self.buf.endswith(t[:k])), default=0)
            emit = self.buf[: len(self.buf) - hold]
            if emit:
                out.append((kind, emit))
            self.buf = self.buf[len(emit):]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        out = [("reasoning" if self.thinking else "token", self.buf)] if self.buf else []
        self.buf, self.thinking = "", False
        return out


def _to_lc(m: dict):
    return HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])


def run_agent(thread_id: str, messages: list[dict] | None = None, resume: str | None = None,
              model: str | None = None, risk: str = "low") -> Iterator[dict]:
    """Yield events: reasoning | token | tool_call | tool_result | ask | cache | done.

    Start a turn with `messages`; after an `ask` event, continue it with `resume=<user's answer>`.
    A chat's first message may be answered from the response cache (see cache.py).
    """
    model = model or settings.default_model()
    mcfg = settings.model_config(model)
    if not mcfg["enabled"]:
        yield {"type": "error", "message": f"Model '{model}' is disabled in config.yaml."}
        return
    first = messages[0]["content"] if resume is None and messages and len(messages) == 1 and messages[0]["role"] == "user" else None
    if risk != "low":
        first = None  # never serve or store cached answers for suspicious input
    if first is not None:
        if hit := cache.lookup(model, mcfg, first):
            events, kind, score = hit
            yield {"type": "cache", "kind": kind, "score": score}
            yield from events
            yield {"type": "done"}
            return
    recorded: list[dict] = []
    guard_state: dict = {}
    for ev in guard_stream(_run_graph(thread_id, messages, resume, model, mcfg, hardened=risk == "medium"), guard_state):
        if first is not None:
            recorded.append(ev)
            if ev["type"] == "done":
                try:
                    if not guard_state.get("redacted"):  # an answer that needed redaction is not cached
                        cache.store(model, mcfg, first, recorded)
                except Exception as e:  # caching must never break an answer
                    log.warning("could not cache answer: %s", e)
        yield ev


def _run_graph(thread_id: str, messages: list[dict] | None, resume: str | None, model: str, mcfg: dict,
               hardened: bool = False) -> Iterator[dict]:
    max_steps = int(mcfg["max_steps"])
    cfg = {"configurable": {"thread_id": thread_id, "model": model, "hardened": hardened}, "recursion_limit": max_steps * 2 + 1}
    cbs, meta = observability.callbacks(thread_id, model)
    if cbs:
        cfg.update(callbacks=cbs, metadata=meta, run_name="chat")
    inp = Command(resume=resume) if resume is not None else {"messages": [_to_lc(m) for m in messages or []]}
    asked = False
    streamed = False
    splitter = ThinkSplitter()
    try:
        for mode, data in graph.stream(inp, cfg, stream_mode=["messages", "updates"]):
            if mode == "messages":
                chunk, meta = data
                if meta.get("langgraph_node") != "agent" or not isinstance(chunk, AIMessageChunk):
                    continue
                if thought := chunk.additional_kwargs.get("reasoning_content"):
                    yield {"type": "reasoning", "text": thought}
                if isinstance(chunk.content, str) and chunk.content:
                    streamed = True
                    for kind, text in splitter.feed(chunk.content):
                        yield {"type": kind, "text": text}
            elif "__interrupt__" in data:
                asked = True
                yield {"type": "ask", **data["__interrupt__"][0].value}
            elif "agent" in data:
                for kind, text in splitter.flush():
                    yield {"type": kind, "text": text}
                last = data["agent"]["messages"][-1]
                if not streamed and not last.tool_calls and _text(last).strip():
                    yield {"type": "token", "text": _text(last)}  # a reply that was not streamed (e.g. the empty-answer notice)
                streamed = False
                for tc in data["agent"]["messages"][-1].tool_calls:
                    if tc["name"] != "ask_user":
                        yield {"type": "tool_call", "id": tc["id"], "name": tc["name"], "args": tc["args"]}
            elif "tools" in data:
                for m in data["tools"]["messages"]:
                    if m.name != "ask_user":
                        yield {"type": "tool_result", "id": m.tool_call_id, "output": m.artifact or m.content}
    except GraphRecursionError:
        yield {"type": "token", "text": f"\n\n*(Stopped after {max_steps} steps.)*"}
    finally:
        if not asked:  # turn finished (or was aborted): free its checkpoint
            graph.checkpointer.delete_thread(thread_id)
        if cbs:
            observability.flush()
    if not asked:
        yield {"type": "done"}
