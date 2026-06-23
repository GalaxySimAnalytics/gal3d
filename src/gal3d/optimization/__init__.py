"""
Module for applying optimization, including various optimization algorithms, parameter definitions, result handling, and more.
"""

from typing import TYPE_CHECKING

from .optimizer import Optimizer
from .parameter import Parameters

__all__ = ["Optimizer", "Parameters", "ModelIO", "ModelResult", "Models", "FreeModel"]


# Lazy imports to avoid circular imports with gal3d.shape
def __getattr__(name: str):  # type: ignore
    if name == "ModelIO":
        from .model_io import ModelIO

        return ModelIO
    if name in ("ModelResult", "Models", "FreeModel"):
        from . import result as _result

        return getattr(_result, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    # For type checkers only; does not run at runtime
    from .model_io import ModelIO
    from .result import FreeModel, ModelResult, Models
