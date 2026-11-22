"""Tool registry. Add a tool by decorating a function with @tool in any module under tools/."""

import inspect
from collections.abc import Callable

from langchain_core.tools import BaseTool, StructuredTool

TOOLS: list[BaseTool] = []
BY_NAME: dict[str, BaseTool] = {}


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """Register `fn` as a LangChain tool; its docstring is the description, type hints build the schema."""
    t = StructuredTool.from_function(fn, name=fn.__name__, description=inspect.cleandoc(fn.__doc__ or ""))
    TOOLS.append(t)
    BY_NAME[t.name] = t
    return fn


def clip(text: str, limit: int = 6000) -> str:
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"
