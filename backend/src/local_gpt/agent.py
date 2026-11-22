"""The harness: a LangGraph agent (model <-> tools loop) with human-in-the-loop clarification.

The model may call `ask_user`; that pauses the graph via `interrupt()` until the user answers,
then the run resumes from its checkpoint.
"""

import logging
import re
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
from langgraph.types import Command

from . import cache, config as settings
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


def build_llm(model: str, cfg: dict, reasoning: bool | None, **override):
    options = {k: cfg[k] for k in _SAMPLING if cfg.get(k) is not None} | override
    llm = ChatOllama(
        model=model,
        base_url=settings.server()["base_url"],
        reasoning=reasoning,
        keep_alive=cfg["keep_alive"],
        **options,
    )
    tools = [t for t in TOOLS if t.name in cfg["tools"]]
    return llm.bind_tools(tools) if tools else llm


def agent_node(state: MessagesState, config: RunnableConfig) -> dict:
    model = config["configurable"].get("model") or settings.default_model()
    cfg = settings.model_config(model)
    llm = build_llm(model, cfg, reasoning_for(model, state["messages"], cfg))
    return {"messages": [llm.invoke([SystemMessage(cfg["system_prompt"]), *state["messages"]])]}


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
            [SystemMessage(cfg["system_prompt"]), *hello]
        )
        log.info("warmed up %s", model)
    except Exception as e:  # best effort only
        log.warning("warm-up of %s failed: %s", model, e)


def tools_node(state: MessagesState, config: RunnableConfig) -> dict:
    allowed = settings.model_config(config["configurable"].get("model") or settings.default_model())["tools"]
    calls = state["messages"][-1].tool_calls
    # Questions first: on resume this node re-runs from the top, so nothing with side effects
    # (web/python) may execute before an interrupt.
    calls = sorted(calls, key=lambda c: c["name"] != "ask_user")
    out = []
    for c in calls:
        tool = BY_NAME.get(c["name"]) if c["name"] in allowed else None
        try:
            result = tool.invoke(c["args"]) if tool else f"Error: unknown tool {c['name']}"
        except GraphBubbleUp:
            raise  # an interrupt, not a failure
        except Exception as e:  # tool errors go back to the model so it can recover
            result = f"Error: {type(e).__name__}: {e}"
        out.append(ToolMessage(content=str(result), tool_call_id=c["id"], name=c["name"]))
    return {"messages": out}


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
              model: str | None = None) -> Iterator[dict]:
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
    if first is not None:
        if hit := cache.lookup(model, mcfg, first):
            events, kind, score = hit
            yield {"type": "cache", "kind": kind, "score": score}
            yield from events
            yield {"type": "done"}
            return
    recorded: list[dict] = []
    for ev in _run_graph(thread_id, messages, resume, model, mcfg):
        if first is not None:
            recorded.append(ev)
            if ev["type"] == "done":
                try:
                    cache.store(model, mcfg, first, recorded)
                except Exception as e:  # caching must never break an answer
                    log.warning("could not cache answer: %s", e)
        yield ev


def _run_graph(thread_id: str, messages: list[dict] | None, resume: str | None, model: str, mcfg: dict) -> Iterator[dict]:
    max_steps = int(mcfg["max_steps"])
    cfg = {"configurable": {"thread_id": thread_id, "model": model}, "recursion_limit": max_steps * 2 + 1}
    inp = Command(resume=resume) if resume is not None else {"messages": [_to_lc(m) for m in messages or []]}
    asked = False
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
                    for kind, text in splitter.feed(chunk.content):
                        yield {"type": kind, "text": text}
            elif "__interrupt__" in data:
                asked = True
                yield {"type": "ask", **data["__interrupt__"][0].value}
            elif "agent" in data:
                for kind, text in splitter.flush():
                    yield {"type": kind, "text": text}
                for tc in data["agent"]["messages"][-1].tool_calls:
                    if tc["name"] != "ask_user":
                        yield {"type": "tool_call", "id": tc["id"], "name": tc["name"], "args": tc["args"]}
            elif "tools" in data:
                for m in data["tools"]["messages"]:
                    if m.name != "ask_user":
                        yield {"type": "tool_result", "id": m.tool_call_id, "output": m.content}
    except GraphRecursionError:
        yield {"type": "token", "text": f"\n\n*(Stopped after {max_steps} steps.)*"}
    finally:
        if not asked:  # turn finished (or was aborted): free its checkpoint
            graph.checkpointer.delete_thread(thread_id)
    if not asked:
        yield {"type": "done"}
