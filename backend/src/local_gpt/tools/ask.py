from langgraph.types import interrupt

from .registry import tool


@tool
def ask_user(question: str, options: str = "") -> str:
    """Pause the run and ask the user a question. (Model-facing description: prompts.yaml -> tools.ask_user)"""
    opts = [o.strip() for o in options.split(",") if o.strip()]
    return interrupt({"question": question, "options": opts})  # pauses the graph until the user replies
