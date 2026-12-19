"""Projected data and pixel coordinates shared by numerical and plotting code."""

from dataclasses import dataclass

import numpy as np


def bin_centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def pixel_centers(bounds: tuple[float, float], count: int) -> np.ndarray:
    return bin_centers(np.linspace(bounds[0], bounds[1], count + 1))


@dataclass
class ImageData:
    """
    Container for a projected image and its grid information.

    Attributes
    ----------
    value : np.ndarray
        Image array of shape (ny, nx).
    xs : np.ndarray
        X bin centers of shape (nx,).
    ys : np.ndarray
        Y bin centers of shape (ny,).
    xrange : tuple[float, float]
        (xmin, xmax)
    yrange : tuple[float, float]
        (ymin, ymax)
    """

    value: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    xrange: tuple[float, float]
    yrange: tuple[float, float]

    @classmethod
    def from_grid(
        cls, value: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float]
    ) -> "ImageData":
        """Attach pixel centers to a regular grid stored in (y, x) order."""
        ny, nx = value.shape
        return cls(value, pixel_centers(x_range, nx), pixel_centers(y_range, ny), x_range, y_range)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return (self.xrange[0], self.xrange[1], self.yrange[0], self.yrange[1])

    @property
    def nx(self) -> int:
        return self.xs.size

    @property
    def ny(self) -> int:
        return self.ys.size

    @property
    def pixel_area(self) -> float:
        return (self.xrange[1] - self.xrange[0]) * (self.yrange[1] - self.yrange[0]) / (self.nx * self.ny)

    @property
    def total_quantity(self) -> float:
        return np.sum(self.value) * self.pixel_area
