"""Tool registry. Add a tool by decorating a function with @tool in any module under tools/."""

import inspect
from collections.abc import Callable

REGISTRY: dict[str, Callable[..., str]] = {}
SCHEMAS: list[dict] = []

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """Register `fn`; its docstring is the description and its type hints build the schema."""
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = {"type": _JSON_TYPES.get(p.annotation, "string")}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    REGISTRY[fn.__name__] = fn
    SCHEMAS.append({"type": "function", "function": {
        "name": fn.__name__,
        "description": inspect.cleandoc(fn.__doc__ or ""),
        "parameters": {"type": "object", "properties": props, "required": required},
    }})
    return fn


def clip(text: str, limit: int = 6000) -> str:
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"
