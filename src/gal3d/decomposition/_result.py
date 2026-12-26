"""Physical observables of an additive, nested superellipsoid model."""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import gammaln
from scipy.stats import qmc

from gal3d.density import DensitySource

from . import _kernels_cy
from ._basis import Basis
from ._field import _array, _frame, _integer

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ._fit import FitStage


def _log_radius(values: np.ndarray) -> np.ndarray:
    """Log of the radius of a sphere enclosing the same volume."""
    inverse = 1.0 / values[:, 10:13]
    log_volume = (
        values[:, :3].sum(axis=1)
        + np.log(8.0)
        + gammaln(1.0 + inverse).sum(axis=1)
        - gammaln(1.0 + inverse.sum(axis=1))
    )
    return (log_volume - np.log(4.0 * np.pi / 3.0)) / 3.0


def _surface_values(basis: Basis, controls: np.ndarray, log_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert the monotone volume coordinate and apply the same tails as the density kernel."""
    physical = basis.physical(controls).T
    left, right = _log_radius(physical[[0, -1]])
    target = np.clip(log_r, left, right)
    lo = np.full_like(target, basis.start)
    hi = np.full_like(target, basis.stop)
    for _ in range(50):
        mid = (lo + hi) / 2.0
        inner = _log_radius(basis.B(mid) @ physical) < target
        lo[inner] = mid[inner]
        hi[~inner] = mid[~inner]
    values = basis.B((lo + hi) / 2.0) @ physical
    # Outside the spline interval the boundary shape is held fixed and
    # scaled homothetically, so the log-radius offset equals the offset in t.
    delta = log_r - target
    values[:, :3] += delta[:, None]
    values[:, 3] -= 4.5 * np.maximum(delta, 0.0)
    values[:, 3] -= 0.035 * np.expm1(2.0 * np.minimum(delta, 0.0))
    return values, delta != 0.0


@dataclass(frozen=True, eq=False, kw_only=True)
class DecompositionResult(DensitySource):
    """A sum of independently nested stellar density components.

    Positions, radii and masses use the units of the input particle data.
    For a world-space row vector ``x``, internal coordinates are
    ``(x - origin) @ frame / scale``. All components use the same normalizing
    mass ``total_mass``. The inferred ``mass_fractions`` refer to the fitting
    aperture. They are descriptive, and are already accounted for in the
    fitted densities.

    Call the result directly to evaluate the total density or use
    :meth:`component` to isolate one contribution. Both support the standard
    :class:`~gal3d.density.DensitySource` line-of-sight projections.
    """

    controls: np.ndarray = field(repr=False)
    origin: np.ndarray
    frame: np.ndarray
    scale: float
    total_mass: float
    mass_fractions: np.ndarray
    loss: float
    diagnostics: tuple[FitStage, ...]
    _basis: Basis = field(init=False, repr=False, default_factory=Basis)
    _coefficients: tuple[np.ndarray, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Certify every family and retain a snapshot of the solver's arrays."""
        if np.ndim(self.controls) != 3 or not self.n_components:
            raise ValueError("controls must contain one matrix per component")
        arrays = {
            "controls": _array(self.controls, "controls", (self.n_components, 12, self._basis.n)),
            "origin": _array(self.origin, "origin", (3,)),
            "frame": _frame(self.frame),
            "mass_fractions": _array(self.mass_fractions, "mass_fractions", (self.n_components,)),
        }
        for name, array in arrays.items():
            value = array.copy(order="C")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if not (0 < self.scale < np.inf and 0 < self.total_mass < np.inf):
            raise ValueError("scale and total_mass must be finite and positive")
        if not 0 <= self.loss < np.inf:
            raise ValueError("loss must be finite and nonnegative")
        if np.any(self.mass_fractions < 0) or not np.isclose(self.mass_fractions.sum(), 1.0):
            raise ValueError("mass_fractions must be nonnegative and sum to one")
        for x in self.controls:
            self._basis.certify(x)
        object.__setattr__(self, "_coefficients", tuple(self._basis.coeff(x) for x in self.controls))

    @property
    def n_components(self) -> int:
        """Number of fitted families, including the single-component case."""
        return len(self.controls)

    def component(self, component_index: int) -> DensitySource:
        """Return a projectable density source for one zero-based component."""
        k = index(component_index)
        if not 0 <= k < self.n_components:
            raise IndexError("component index out of range")
        return _Component(self, k)

    def _densities(self, pos: np.ndarray, coefficients: tuple[np.ndarray, ...]) -> np.ndarray:
        """Evaluate the chosen components in batches to bound native workspace."""
        out = np.empty((len(pos), len(coefficients)))
        batch = 32768
        for start in range(0, len(pos), batch):
            block = pos[start : start + batch]
            points = np.ones((len(block), 5))
            points[:, :3] = (block - self.origin) @ self.frame / self.scale
            if not np.isfinite(points).all():
                raise ValueError("positions must be finite in the fitted frame")
            guess = np.log(np.maximum(np.linalg.norm(points[:, :3], axis=1), np.exp(self._basis.start)))
            for j, coeff in enumerate(coefficients):
                pred = _kernels_cy.evaluate(points, coeff, self._basis.start, self._basis.dt, guess.copy())
                out[start : start + len(block), j] = pred[:, 0]
        out *= self.total_mass / self.scale**3
        return out

    def _evaluate_density(self, pos: np.ndarray) -> np.ndarray:
        return self._densities(pos, self._coefficients).sum(axis=1)

    def density(self, pos: ArrayLike) -> np.ndarray:
        """Evaluate total mass density for one world position or an (N, 3) array."""
        return self(pos)

    def component_densities(self, pos: ArrayLike) -> np.ndarray:
        """Evaluate mass densities with components on the last axis.

        A single position returns a vector of length K. An (N, 3) input
        returns an (N, K) array whose rows sum to :meth:`density`.
        """
        values = self._densities(self.to_3d_array(pos), self._coefficients)
        return values[0] if np.ndim(pos) == 1 else values

    def responsibilities(self, pos: ArrayLike) -> np.ndarray:
        """Return each component's fraction of the total density at each point."""
        values = self.component_densities(pos)
        total = values.sum(axis=-1, keepdims=True)
        if np.any(total <= 0) or not np.isfinite(total).all():
            raise FloatingPointError("density fractions require finite, positive total density")
        return values / total

    def profiles(self, radii: ArrayLike) -> dict[str, np.ndarray]:
        """Sample each family's own equal-volume surfaces at physical radii.

        Parameters
        ----------
        radii : array_like, shape (N,)
            Positive radii of spheres having the same volumes as the surfaces.

        Returns
        -------
        dict of str to ndarray
            The leading dimensions are (K, N). Keys include ``radius``, ``rho``,
            ``a``, ``b``, ``c``, ``eps_ab``, ``eps_ac``, the powers ``p_a``, ``p_b``,
            ``p_c`` (2 for ellipsoids), and the boolean ``extrapolated`` marking
            radii outside the spline knots. ``center`` contains world positions
            and the columns of each ``axes`` matrix are world-space unit vectors
            along a, b and c. In the fixed fitting frame, ``pa_deg`` measures the
            projected major axis from +x towards +y modulo 180 degrees in
            [-90, 90). It is undefined for a vertical major axis and may be
            poorly constrained for round components. ``inc_c_deg`` is the acute
            angle of the short axis to the fitting frame's z axis.

        Notes
        -----
        Different components generally sample different points in space at
        the same radius. Use :meth:`shell_profiles` to add component densities.
        """
        r = np.asarray(radii, dtype=np.float64)
        if r.ndim != 1 or not r.size or not np.all(np.isfinite(r) & (r > 0)):
            raise ValueError("radii must be a nonempty vector of positive finite lengths")
        log_r = np.log(r) - np.log(self.scale)
        surfaces = [_surface_values(self._basis, x, log_r) for x in self.controls]
        z = np.stack([values for values, _ in surfaces])
        abc = np.exp(z[:, :, :3]) * self.scale
        q = Rotation.from_euler("ZYX", z[:, :, 7:10].reshape(-1, 3)).as_matrix().reshape(*z.shape[:2], 3, 3)
        x, y = q[:, :, 0, 0], q[:, :, 1, 0]
        pa = (np.degrees(np.arctan2(y, x)) + 90.0) % 180.0 - 90.0
        pa[np.hypot(x, y) < 1e-12] = np.nan
        return {
            "radius": np.broadcast_to(r, z.shape[:2]).copy(),
            "rho": np.exp(z[:, :, 3]) * (self.total_mass / self.scale**3),
            "a": abc[:, :, 0],
            "b": abc[:, :, 1],
            "c": abc[:, :, 2],
            "eps_ab": 1.0 - abc[:, :, 1] / abc[:, :, 0],
            "eps_ac": 1.0 - abc[:, :, 2] / abc[:, :, 0],
            "center": self.origin + self.scale * (z[:, :, 4:7] @ self.frame.T),
            "axes": self.frame @ q,
            "pa_deg": pa,
            "inc_c_deg": np.degrees(np.arccos(np.minimum(np.abs(q[:, :, 2, 2]), 1.0))),
            "p_a": z[:, :, 10],
            "p_b": z[:, :, 11],
            "p_c": z[:, :, 12],
            "extrapolated": np.stack([outside for _, outside in surfaces]),
        }

    def shell_profiles(
        self, edges: ArrayLike, *, samples_per_shell: int = 4096, seed: int = 0
    ) -> dict[str, np.ndarray]:
        """Estimate mean densities in common spherical shells about ``origin``.

        Parameters
        ----------
        edges : array_like, shape (N + 1,)
            Strictly increasing, nonnegative physical distances.
        samples_per_shell : int
            Number of volume-uniform Sobol samples per bin, a power of two.
            Each shell reuses the same scrambled sequence.
        seed : int
            Scrambling seed.

        Returns
        -------
        dict of str to ndarray
            ``edges`` are the input boundaries. ``component_densities`` and
            ``fractions`` have shape (K, N). ``density`` is the sum of the
            component means in each shell. Fractions are ratios of shell
            masses, so they need not match mean pointwise responsibilities.
        """
        r = np.asarray(edges, dtype=np.float64)
        if r.ndim != 1 or r.size < 2 or not np.isfinite(r).all() or r[0] < 0.0 or np.any(np.diff(r) <= 0.0):
            raise ValueError("edges must be finite, nonnegative and strictly increasing")
        n = _integer(samples_per_shell, "samples_per_shell", 1)
        seed = _integer(seed, "seed", 0)
        if n & (n - 1):
            raise ValueError("samples_per_shell must be a positive power of two")
        u, polar, azimuth = qmc.Sobol(3, scramble=True, seed=seed).random_base2(n.bit_length() - 1).T
        z = 2.0 * polar - 1.0
        xy = np.sqrt(1.0 - z**2)
        phi = 2.0 * np.pi * azimuth
        directions = np.column_stack((xy * np.cos(phi), xy * np.sin(phi), z)) @ self.frame.T
        means = np.empty((self.n_components, len(r) - 1))
        for j, (low, high) in enumerate(zip(r[:-1], r[1:], strict=True)):
            radius = high * np.cbrt(u + (1.0 - u) * (low / high) ** 3)
            means[:, j] = self.component_densities(self.origin + radius[:, None] * directions).mean(axis=0)
        total = means.sum(axis=0)
        if np.any(total <= 0) or not np.isfinite(total).all():
            raise FloatingPointError("shell fractions require finite, positive total density")
        return {"edges": r.copy(), "density": total, "component_densities": means, "fractions": means / total}


@dataclass(frozen=True, eq=False)
class _Component(DensitySource):
    """Evaluate one contribution without evaluating the other components."""

    model: DecompositionResult
    component_index: int

    def _evaluate_density(self, pos: np.ndarray) -> np.ndarray:
        coeff = self.model._coefficients[self.component_index]
        return self.model._densities(pos, (coeff,))[:, 0]
