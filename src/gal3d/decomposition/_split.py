"""Positive residual-based initialization of another overlapping family."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import isotonic_regression

from ._mixture import loss

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._basis import Basis
    from ._mixture import Mixture

# The search here only initializes the *new* family. All radial controls
# (including the previous families) are optimized continuously afterwards.
_SHAPES = {
    "flat": ((0.96, 0.11), (0.72, 0.19), (0.96, 0.29), (0.48, 0.19), (0.84, 0.42)),
    "thick": ((0.98, 0.87), (0.82, 0.7), (0.98, 0.52), (0.68, 0.51), (0.56, 0.43)),
    "elongated": ((0.33, 0.26), (0.52, 0.25), (0.78, 0.34), (0.77, 0.57), (0.43, 0.4)),
}
_ANGLES = {
    "flat": (0.0, 0.56, -0.56, 1.25),
    "thick": (0.0, 0.67, -0.67, 1.45),
    "elongated": (0.28, -0.28, 1.0, -1.0, 1.52),
}
STARTS = tuple(_SHAPES)


def _ellipsoids(basis: Basis, xyz: np.ndarray, start: str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield coaxial trial controls and the corresponding log radii."""
    x, y, z = xyz.T
    for angle in _ANGLES[start]:
        c, s = np.cos(angle), np.sin(angle)
        u, v = c * x + s * y, c * y - s * x
        for q, f in _SHAPES[start]:
            trial = np.zeros((12, basis.n))
            trial[0] = -np.log(q)
            trial[1] = np.log(q / f)
            trial[6] = angle
            trial[9:] = 2
            radius = (q * f) ** (1 / 3) * np.sqrt(u**2 + (v / q) ** 2 + (z / f) ** 2)
            yield trial, np.log(np.maximum(radius, np.finfo(float).tiny))


def _profile(
    gre: np.ndarray, weight: np.ndarray, model: np.ndarray, correction: np.ndarray, fraction: float
) -> np.ndarray:
    """Approximate the missing density by a positive monotone radial profile."""
    used = np.flatnonzero(weight > 0)
    target = np.maximum(correction[used] + fraction * model[used], 0.03 * fraction * model[used])
    result = isotonic_regression(target / weight[used], weights=weight[used], increasing=False)
    density = np.interp(gre, gre[used], np.log(result.x))
    last = used[-1]
    density[last + 1 :] = density[last] - 4.5 * (gre[last + 1 :] - gre[last])
    return np.minimum.accumulate(density + 0.03 * gre) - 0.03 * gre


def split(parent: Mixture, start: str) -> np.ndarray:
    """Reduce the parent density, then approximate the residual in each trial frame.

    Linearizing log((1-f)*model + new) around the old total gives a weighted
    regression on the new density with weights proportional to volume/model².
    Ranking uses the actual log of the sum.
    """
    basis = parent.basis
    p = parent.points
    total = parent.values.sum(axis=1)
    w = p[:, 3] / total**2
    correction = w * total * (np.log(p[:, 4]) - np.log(total))
    boundaries = (basis.gre[1:] + basis.gre[:-1]) * 0.5
    best = np.inf
    seed = None
    for trial, t in _ellipsoids(basis, p[:, :3], start):
        bins = np.searchsorted(boundaries, t)
        weight = np.bincount(bins, w, minlength=basis.n)
        model = np.bincount(bins, w * total, minlength=basis.n)
        residual = np.bincount(bins, correction, minlength=basis.n)
        design = basis.B(np.clip(t, basis.start, basis.stop))
        extension = 0.035 * (1 - np.exp(2 * np.minimum(t - basis.start, 0))) - 4.5 * np.maximum(t - basis.stop, 0)
        for fraction in (0.035, 0.13, 0.34, 0.60):
            trial[2] = _profile(basis.gre, weight, model, residual, fraction)
            density = np.exp(design @ trial[2] + extension)
            score = loss(p, (1 - fraction) * total + density)
            if score < best:
                best = score
                seed = np.concatenate([parent.x, trial[None]])
                seed[:-1, 2] += np.log1p(-fraction)
    if seed is None:
        raise RuntimeError(f"Unable to initialize a finite {start} component")
    return seed
