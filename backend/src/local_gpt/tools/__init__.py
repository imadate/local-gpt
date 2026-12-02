"""Importing a tool module registers its tools. To add one, create a module and import it here."""

from . import ask, clock, code, web  # noqa: F401
from .registry import BY_NAME, TOOLS

__all__ = ["BY_NAME", "TOOLS"]
