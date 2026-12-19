"""
Base classes and plugin management for projecting 3D models to 2D images.

This module provides the projector base class, caching utilities, and the
plugin manager used by visualization backends.
"""

import inspect
import logging
from abc import abstractmethod
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from gal3d.plugin import PluginBase, PluginManager
from gal3d.util.func_cache import CacheDict

from .image import ImageData

__all__ = ["ModelProjectorBase", "ModelProjector", "ImageData"]

logger = logging.getLogger("gal3d.visualization.model_projector")


Image_F = TypeVar("Image_F", bound=Callable[..., Any])


class ModelProjectorBase(PluginBase):
    """
    Abstract base class for model projectors that generate 2D projections.

    Notes
    -----
    - Automatic plugin registration of subclasses
    - Image caching to avoid recomputation
    - Convenience rotations for XZ and YZ projections

    Subclasses must implement ``_image(...) -> ImageData``.

    Examples
    --------
    >>> from gal3d.visualization.model_projector import ModelProjectorBase
    >>> from gal3d.visualization.image import ImageData
    >>> import numpy as np
    >>>
    >>> class SimpleDensityProjector(ModelProjectorBase):
    ...     def _image(self, x_range, y_range, nbins=100, z_range=(-20, 20), rotation=None, **kwargs):
    ...         xs = np.linspace(*x_range, nbins)
    ...         ys = np.linspace(*y_range, nbins)
    ...         X, Y = np.meshgrid(xs, ys, indexing="xy")
    ...         img = np.exp(-(X**2 + Y**2))
    ...         return ImageData(value=img, xs=xs, ys=ys, xrange=x_range, yrange=y_range)
    >>>
    >>> proj = SimpleDensityProjector()
    >>> img = proj.image(x_range=(-5, 5), y_range=(-5, 5), nbins=200)
    >>> img.value.shape
    (200, 200)
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register subclass as a ModelProjector plugin."""
        super().__init_subclass__(**kwargs)
        ModelProjector.register(cls)

    def __init__(self, cache_len: int = 100):
        """
        Parameters
        ----------
        cache_len : int, default=100
            Maximum number of inputs to store in the image cache.
        """
        self._image_cache: CacheDict[tuple[Any, ...], ImageData] = CacheDict(cache_len=cache_len)

    @staticmethod
    def ImageCache(func: Image_F) -> Image_F:
        """Decorator for caching image results based on input parameters.

        Prevents recomputation of images with the same input parameters.

        Parameters
        ----------
        func : callable
            The function to be decorated, typically the _image method.

        Returns
        -------
        callable
            Wrapped function that includes caching behavior.
        """

        signature = inspect.signature(func)
        method = (func.__module__, func.__qualname__)

        @wraps(func)
        def wrapper(self: "ModelProjectorBase", *args: Any, **kwargs: Any) -> ImageData:
            # Bind once per call so omitted defaults and explicit values share a key.
            call = signature.bind(self, *args, **kwargs)
            call.apply_defaults()
            arguments = call.args
            if call.kwargs or len(arguments) != 6:
                # Extra plugin options can be mutable or have custom equality.
                return func(self, *args, **kwargs)

            _, x_range, y_range, nbins, z_range, rotation = arguments
            # Retain full ranges and array metadata so invalid requests cannot
            # match a valid projection and bypass the wrapped method's checks.
            orientation = None if rotation is None else (rotation.shape, rotation.dtype, rotation.tobytes())
            key = (method, tuple(x_range), tuple(y_range), type(nbins), nbins, tuple(z_range), orientation)
            if key in self._image_cache:
                logger.debug("Using cached projection for %s", method)
                return self._image_cache[key]

            image = func(self, *args, **kwargs)
            self._image_cache[key] = image
            return image

        return cast("Image_F", wrapper)

    def _validate_range(self, value_range: Sequence[float], name: str) -> None:
        """Validate that a range is a tuple of two floats with min < max.

        Parameters
        ----------
        value_range : sequence of float
            The range to validate.
        name : str
            The name of the range for error messages.

        Raises
        ------
        ValueError
            If the range is invalid.
        """
        if len(value_range) != 2 or value_range[0] >= value_range[1]:
            raise ValueError(f"Invalid {name}: {value_range}. Must be (min, max) with min < max")

    @ImageCache
    def image(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nbins: int = 100,
        z_range: tuple[float, float] = (-20, 20),
        rotation: NDArray[np.float64] | None = None,
        **kwargs: Any,
    ) -> ImageData:
        """Generate a projected image of the model with caching.

        Parameters
        ----------
        x_range : Tuple of float
            The (min, max) range in x-direction for the projection.
        y_range : Tuple of float
            The (min, max) range in y-direction for the projection.
        nbins : int, default=100
            Number of bins in each dimension for the projection.
        z_range : Tuple of float, default=(-20, 20)
            The (min, max) range in z-direction to include in the projection.
        rotation : ndarray, optional
            3x3 rotation matrix to apply to the model before projection.
            If None, no rotation is applied (identity matrix).
        **kwargs : dict
            Additional keyword arguments for specific projection implementations.

        Returns
        -------
        ImageData
            The projected image data.

        Raises
        ------
        ValueError
            If provided ranges are invalid or inconsistent.
        """
        # Input validation
        self._validate_range(x_range, "x_range")
        self._validate_range(y_range, "y_range")
        self._validate_range(z_range, "z_range")
        if nbins <= 0:
            raise ValueError(f"Invalid nbins: {nbins}. Must be positive")

        if rotation is not None and rotation.shape != (3, 3):
            raise ValueError(f"Rotation matrix must be 3x3, got {rotation.shape}")

        return self._image(x_range, y_range, nbins, z_range=z_range, rotation=rotation, **kwargs)

    @abstractmethod
    def _image(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nbins: int = 100,
        z_range: tuple[float, float] = (-20, 20),
        rotation: NDArray[np.float64] | None = None,
        **kwargs: Any,
    ) -> ImageData:
        """Abstract method to generate a projected image.

        This method must be implemented by subclasses to perform
        the actual image generation.

        Parameters
        ----------
        x_range : Tuple of float
            The (min, max) range in x-direction for the projection.
        y_range : Tuple of float
            The (min, max) range in y-direction for the projection.
        nbins : int, default=100
            Number of bins in each dimension for the projection.
        z_range : Tuple of float, default=(-20, 20)
            The (min, max) range in z-direction to include in the projection.
        rotation : ndarray, default=identity matrix
            3x3 rotation matrix to apply to the model before projection.
        **kwargs : dict
            Additional keyword arguments for specific projection methods.

        Returns
        -------
        ImageData
            The projected image data.
        """
        raise NotImplementedError("Subclasses must implement the '_image' method to generate a projected image.")

    def image_xz(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nbins: int = 100,
        z_range: tuple[float, float] = (-20, 20),
    ) -> ImageData:
        """Generate a projection in the x-z plane (viewing along +y).

        This is a convenience method that applies the appropriate
        rotation (transposed) to view the model from the y direction.

        Parameters
        ----------
        x_range : Tuple of float
            The (min, max) range in x-direction for the projection.
        y_range : Tuple of float
            The (min, max) range in z-direction for the projection (after rotation).
        nbins : int, default=100
            Number of bins in each dimension for the projection.
        z_range : Tuple of float, default=(-20, 20)
            The (min, max) range in y-direction (after rotation) to include in the projection.

        Returns
        -------
        ImageData
            The projected image in the x-z plane.
        """
        from .hist2d import which_pos_to_rotation

        return self.image(x_range, y_range, nbins, z_range, rotation=which_pos_to_rotation((0, 2)))

    def image_yz(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nbins: int = 100,
        z_range: tuple[float, float] = (-20, 20),
    ) -> ImageData:
        """Generate a projection in the y-z plane (viewing along +x).

        This is a convenience method that applies the appropriate
        rotation (transposed) to view the model from the x direction.

        Parameters
        ----------
        x_range : Tuple of float
            The (min, max) range in y-direction for the projection (after rotation).
        y_range : Tuple of float
            The (min, max) range in z-direction for the projection (after rotation).
        nbins : int, default=100
            Number of bins in each dimension for the projection.
        z_range : Tuple of float, default=(-20, 20)
            The (min, max) range in x-direction (after rotation) to include in the projection.

        Returns
        -------
        ImageData
            The projected image in the y-z plane.
        """
        from .hist2d import which_pos_to_rotation

        return self.image(x_range, y_range, nbins, z_range, rotation=which_pos_to_rotation((1, 2)))


class ModelProjector(PluginManager[ModelProjectorBase]):
    """Factory class for accessing registered ModelProjector plugins."""

    _plugins = {}
    _plugin_module = "gal3d.visualization.model_projector_plugins"
    _base_class = ModelProjectorBase
