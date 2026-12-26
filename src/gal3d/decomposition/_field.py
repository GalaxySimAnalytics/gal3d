"""Particle coordinates and volume quadrature for additive density fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


# Sixteen equal-count strata in equivalent-volume radius. The two flattenings
# describe separate operations: sampling the aperture and estimating density.
_EDGES = np.r_[0.0, np.geomspace(0.085, 12.0, 16)]
_VOLUME = np.diff(_EDGES**3) / _EDGES[-1] ** 3
_APERTURE = np.array([1.0, 1.0, 0.45]) / 0.45 ** (1 / 3)
_METRIC = np.array([1.0, 1.0, 1.0 / 0.42]) * 0.42 ** (1 / 3)


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _array(values: ArrayLike, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


def _frame(values: ArrayLike) -> np.ndarray:
    axes = _array(values, "frame", (3, 3))
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-7, rtol=0) or np.linalg.det(axes) <= 0:
        raise ValueError("frame must be orthonormal and right-handed")
    return axes


@dataclass(frozen=True, eq=False)
class DensityField:
    """Volume quadrature and its transformation back to physical units.

    Each row of `points` contains local x, y, z, a positive volume weight
    and a positive density. Weights sum to one. Given a world position
    `p` (row vector), its local coordinates are
    `((p - origin) @ frame) / scale`. Density in physical units equals
    the stored density times `total_mass / scale**3`. The integral inside
    the sampled domain need not equal the total particle mass.
    """

    points: np.ndarray
    origin: np.ndarray
    frame: np.ndarray
    scale: float
    total_mass: float

    def __post_init__(self) -> None:
        if np.ndim(self.points) != 2 or len(self.points) == 0:
            raise ValueError("points must be a nonempty (N, 5) array")
        p = _array(self.points, "points", (len(self.points), 5))
        if np.any(p[:, 3:] <= 0) or not np.isclose(p[:, 3].sum(), 1.0, rtol=1e-7):
            raise ValueError("Volume weights and densities must be positive and weights must sum to one")
        for name in ("scale", "total_mass"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        origin = _array(self.origin, "origin", (3,))
        for name, a in (("points", p), ("origin", origin), ("frame", _frame(self.frame))):
            owned = a.copy(order="C")
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    def subsample(self, power: int) -> DensityField:
        """Keep a Sobol prefix of 2**power points per radial stratum for initialization.

        Smaller fields and custom quadratures without the stratified weights
        produced by `build_field` are used intact.
        """
        power = _integer(power, "power", 0)
        count, remainder = divmod(len(self.points), len(_VOLUME))
        if remainder or count == 0 or count & (count - 1) or power >= count.bit_length() - 1:
            return self
        blocks = self.points.reshape(len(_VOLUME), count, 5)
        if not np.allclose(blocks[:, :, 3], _VOLUME[:, None] / count, atol=0, rtol=1e-7):
            return self
        subset = blocks[:, : 2**power].copy()
        subset[:, :, 3] = _VOLUME[:, None] / 2**power
        return DensityField(subset.reshape(-1, 5), self.origin, self.frame, self.scale, self.total_mass)


def _center(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Recenter on progressively smaller mass-weighted subsets."""
    center = np.median(pos, axis=0)
    keep = np.arange(len(mass))
    target = max(2000, int(0.001 * len(mass)))
    while len(keep) > target:
        delta = pos[keep] - center
        r2 = np.einsum("ij,ij->i", delta, delta)
        size = max(target, int(0.74 * len(keep)))
        keep = keep[np.argpartition(r2, size - 1)[:size]]
        center = np.average(pos[keep], axis=0, weights=mass[keep])
    return center


def _axes(pos: np.ndarray, mass: np.ndarray, velocities: np.ndarray | None) -> np.ndarray:
    """Use the major and minor directions of the centered second moment."""
    w = mass / mass.sum()
    values, vectors = np.linalg.eigh((pos.T * w) @ pos)
    if values[1] <= np.finfo(float).eps * values[2]:
        raise ValueError("The inner particles do not define a plane. Supply a frame explicitly.")
    x, z = vectors[:, 2], vectors[:, 0]
    if x[np.abs(x).argmax()] < 0:
        x = -x
    if z[np.abs(z).argmax()] < 0:
        z = -z
    if velocities is not None:
        bulk = np.average(velocities, axis=0, weights=w)
        angular_momentum = w @ np.cross(pos, velocities - bulk)
        if z @ angular_momentum < 0:
            z = -z
    return np.column_stack((x, np.cross(z, x), z))


def _quadrature(power: int, seed: int) -> np.ndarray:
    u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power + 4).reshape(len(_VOLUME), -1, 3)
    z = 2 * u[:, :, 1] - 1
    phi = 2 * np.pi * u[:, :, 2]
    r = np.cbrt(_EDGES[:-1, None] ** 3 + u[:, :, 0] * np.diff(_EDGES**3)[:, None])
    transverse = r * np.sqrt(1 - z**2)
    points = np.empty((*r.shape, 5))
    points[:, :, 0] = transverse * np.cos(phi)
    points[:, :, 1] = transverse * np.sin(phi)
    points[:, :, 2] = r * z
    points[:, :, :3] *= _APERTURE
    points[:, :, 3] = _VOLUME[:, None] / 2**power
    return points.reshape(-1, 5)


def _estimate(points: np.ndarray, pos: np.ndarray, weights: np.ndarray, neighbors: int) -> None:
    # The transform has determinant one, so the metric sphere has the same
    # volume in input coordinates. Exclude the boundary particle from its mass.
    tree = cKDTree(pos * _METRIC)
    batch = max(1, min(8192, 2**20 // (neighbors + 1)))
    for start in range(0, len(points), batch):
        q = points[start : start + batch]
        distances, indices = tree.query(q[:, :3] * _METRIC, k=neighbors + 1)
        volume = (4 * np.pi / 3) * distances[:, -1] ** 3
        if not np.isfinite(volume).all() or np.any(volume <= 0):
            raise ValueError("Neighbor volumes must be finite and positive. Check for coincident particles.")
        enclosed = weights[indices[:, :-1]].sum(axis=1)
        q[:, 4] = ((neighbors - 1) / neighbors) * enclosed / volume


def build_field(
    pos: ArrayLike,
    mass: ArrayLike,
    *,
    center: ArrayLike | None = None,
    frame: ArrayLike | None = None,
    velocities: ArrayLike | None = None,
    neighbors: int = 64,
    power: int = 12,
    seed: int = 328,
) -> DensityField:
    """Estimate a stellar density field from unwrapped particle positions.

    Parameters
    ----------
    pos, mass : array_like
        Physical positions of shape (N, 3) and positive masses of shape (N,).
        Unwrap any periodic boundaries before calling this function.
    center, frame : array_like, optional
        Physical origin and a right-handed frame with axes in columns.
        By default, a shrinking sphere determines the center and the mass
        second moment within twice the 3D half-mass radius determines the axes.
    velocities : array_like, optional
        Velocities of shape (N, 3), used only to orient the inferred short
        axis toward the angular momentum of those inner particles.
    neighbors : int, optional
        Number of masses enclosed by the next-neighbor radius, at least two.
        For k neighbors the adopted density convention is the enclosed mass
        divided by the volume out to neighbor k+1, multiplied by (k-1)/k.
        This fixed normalization also scales the fitted physical densities.
    power, seed : int, optional
        Each of 16 strata receives 2**power scrambled Sobol nodes. The aperture
        has axis ratio 0.45 and equivalent-volume radius 12 in internal units.
        One length unit is the half-mass radius divided by 2.8.
    """
    neighbors = _integer(neighbors, "neighbors", 2)
    power = _integer(power, "power", 0)
    seed = _integer(seed, "seed", 0)
    raw = np.asarray(pos)
    if raw.ndim != 2 or len(raw) <= neighbors:
        raise ValueError("pos must be an (N, 3) array with N > neighbors")
    positions = _array(raw, "pos", (len(raw), 3))
    masses = _array(mass, "mass", (len(positions),))
    vel = None if velocities is None else _array(velocities, "velocities", positions.shape)
    total = float(masses.sum())
    if np.any(masses <= 0) or not np.isfinite(total):
        raise ValueError("Particle masses must be positive with a finite sum")

    origin = _center(positions, masses) if center is None else _array(center, "center", (3,))
    shifted = positions - origin
    radius = np.linalg.norm(shifted, axis=1)
    order = np.argsort(radius)
    half = radius[order[np.searchsorted(np.cumsum(masses[order]), total * 0.5)]]
    scale = float(half / 2.8)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Half-mass radius must be finite and positive")
    inside = radius <= 2 * half
    axes = (
        _axes(shifted[inside], masses[inside], None if vel is None else vel[inside]) if frame is None else _frame(frame)
    )
    points = _quadrature(power, seed)
    _estimate(points, (shifted @ axes) / scale, masses / total, neighbors)
    return DensityField(points, origin, axes, scale, total)
