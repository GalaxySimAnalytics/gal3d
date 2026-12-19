"""Numerical projections with plotting loaded on demand."""

from typing import TYPE_CHECKING, Any

from .model_projector import ModelProjector

__all__ = ["show_image_model_residual", "ModelProjector"]

if TYPE_CHECKING:
    from .data_model_residual import show_image_model_residual


def __getattr__(name: str) -> Any:
    if name == "show_image_model_residual":
        from .data_model_residual import show_image_model_residual

        return show_image_model_residual
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
