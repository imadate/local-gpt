from langgraph.types import interrupt

from .registry import tool


@tool
def ask_user(question: str, options: str = "") -> str:
    """Ask the user a clarifying question and wait for their answer. Use ONLY when the request is
    ambiguous or missing a detail you cannot reasonably guess. Ask one short question. `options` is an
    optional comma-separated list of suggested answers."""
    opts = [o.strip() for o in options.split(",") if o.strip()]
    return interrupt({"question": question, "options": opts})  # pauses the graph until the user replies
