"""Importing a tool module registers its tools. To add one, create a module and import it here."""

from . import code, web  # noqa: F401
from .registry import REGISTRY, SCHEMAS

__all__ = ["REGISTRY", "SCHEMAS"]
