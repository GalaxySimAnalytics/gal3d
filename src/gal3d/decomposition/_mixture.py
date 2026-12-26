"""Alternating updates of a positive sum of nested density families."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import BSpline

from . import _kernels_cy
from ._basis import SLOPE_LIMIT
from ._constraints import geometry_step, solve_qp

if TYPE_CHECKING:
    from ._basis import Basis


def loss(points: np.ndarray, total: np.ndarray) -> float:
    """Volume-weighted squared residual in natural log density."""
    if not np.all(np.isfinite(total) & (total > 0)):
        return np.inf
    residual = np.log(total) - np.log(points[:, 4])
    return float(points[:, 3] @ np.square(residual))


class Mixture:
    """Working state for one fit on a fixed quadrature.

    Each family has its own implicit radius at each physical point. Only the
    densities at the same point can be added. A rejected trial never changes
    cached densities, bases or the current objective.
    """

    def __init__(self, basis: Basis, points: np.ndarray, controls: np.ndarray) -> None:
        self.basis = basis
        self.points = points
        self.x = controls.copy()
        self.count = len(controls)
        self.damping = np.full(self.count, 0.024)
        self.local = np.zeros((self.count, basis.n))
        self.radii = np.tile(
            np.log(np.maximum(np.linalg.norm(points[:, :3], axis=1), np.exp(basis.start))), (self.count, 1)
        )
        self.values = np.empty((len(points), self.count))
        self.design: list[np.ndarray] = []
        for k, x in enumerate(controls):
            self.values[:, k] = self._evaluate(x, self.radii[k])[:, 0]
            self.design.append(self._design(self.radii[k]))
        self.loss = loss(points, self.values.sum(axis=1))
        if not np.isfinite(self.loss):
            raise ValueError("The initial model must have positive finite density on the entire quadrature")

    def _evaluate(self, x: np.ndarray, radius: np.ndarray) -> np.ndarray:
        b = self.basis
        return _kernels_cy.evaluate(self.points, b.coeff(x), b.start, b.dt, radius)

    def _design(self, radius: np.ndarray) -> np.ndarray:
        return self.basis.B(np.clip(radius, self.basis.start, self.basis.stop))

    def _update_density(self) -> None:
        """Joint monotone log-density step, including cross-family terms."""
        total = self.values.sum(axis=1)
        fractions = self.values / total[:, None]
        # Differentiating log(sum rho_k) multiplies each score by rho_k / sum.
        jac = np.hstack([design * fractions[:, k, None] for k, design in enumerate(self.design)])
        weights = self.points[:, 3]
        residual = np.log(total) - np.log(self.points[:, 4])
        h = jac.T @ (jac * weights[:, None])
        g = jac.T @ (residual * weights)
        scale = np.sqrt(np.maximum(h.diagonal(), 1e-11))
        slopes = np.kron(np.eye(self.count), self.basis.slopes)
        eye = np.eye(len(g))
        step = solve_qp(
            h / scale[:, None] / scale + 0.004 * eye,
            g / scale,
            np.vstack([-slopes / scale, eye, -eye]),
            np.r_[slopes @ self.x[:, 2].ravel() - SLOPE_LIMIT, -0.82 * scale, -0.82 * scale],
        )
        proposed = self.x[:, 2] + (step / scale).reshape(self.count, -1)
        delta = self.basis.monotone(proposed) - self.x[:, 2]
        shifts = np.column_stack([b @ row for b, row in zip(self.design, delta, strict=True)])
        # At fixed geometry a log-density increment is exactly linear.
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = self.values * np.exp(alpha * shifts)
            score = loss(self.points, trial.sum(axis=1))
            if score < self.loss:
                self.x[:, 2] += alpha * delta
                self.values = trial
                self.loss = score
                return

    def _normal(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Gauss–Newton block with only four local cubic functions per row."""
        b = self.basis
        # A density update also changes d log(rho) / dt in the implicit derivative.
        prediction = self._evaluate(self.x[k], self.radii[k])
        total = self.values.sum(axis=1)
        weight = self.points[:, 3]
        residual = np.log(total) - np.log(self.points[:, 4])
        jac = prediction[:, 1:] @ b.transform
        jac *= (self.values[:, k] / total)[:, None]
        gradient = ((jac * (2 * weight * residual)[:, None]).T @ self.design[k]) * b.scales
        design = BSpline.design_matrix(np.clip(self.radii[k], b.start, b.stop), b.B.t, 3)
        columns = design.indices.reshape(-1, 4)
        entries = (jac * np.sqrt(weight[:, None]))[:, :, None] * design.data.reshape(-1, 1, 4)
        entries[:, 3:6, :] *= np.exp(b.gre[columns])[:, None, :]
        indices = columns[:, None, :] + b.n * np.arange(12, dtype=np.int32)[None, :, None]
        h = _kernels_cy.normal(
            np.ascontiguousarray(entries.reshape(-1, 48)),
            np.ascontiguousarray(indices.reshape(-1, 48), dtype=np.int32),
            gradient.size,
        )
        return h, gradient.ravel()

    def _update_family(self, k: int, ellipsoid: bool) -> None:
        hessian, gradient = self._normal(k)
        others = np.delete(self.values, k, axis=1).sum(axis=1)
        b = self.basis
        touched = np.zeros(b.n, dtype=bool)
        for retry in range(4):
            delta = geometry_step(b, self.x[k], hessian, gradient, self.damping[k], self.local[k], ellipsoid)
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                trial = np.maximum(self.x[k] + alpha * delta, b.lower)
                trial[2] = b.monotone(trial[2])
                # Sampled low-speed directions guide the step, but only the
                # interval test over all radii and directions can accept it.
                failed = ~_kernels_cy.certify(b.coeff(trial), b.dt, 9, 165_000)
                if failed.any():
                    if retry < 3 and alpha <= 0.5:
                        break
                    continue
                radius = self.radii[k].copy()
                density = self._evaluate(trial, radius)[:, 0]
                score = loss(self.points, others + density)
                if score < self.loss:
                    self.x[k] = trial
                    self.radii[k] = radius
                    self.values[:, k] = density
                    self.design[k] = self._design(radius)
                    self.loss = score
                    self.damping[k] = np.clip(self.damping[k] * (0.72 if alpha >= 0.5 else 1.6), 0.0009, 0.6)
                    self.local[k] = np.maximum(self.local[k] - 0.43 * (~touched), 0)
                    return
            if failed.any():
                support = np.unique(np.flatnonzero(failed)[:, None] + np.arange(4))
                self.local[k, support] = np.minimum(self.local[k, support] + 1.7, 10)
                touched[support] = True
            else:
                self.damping[k] = min(1.3, 3.1 * self.damping[k])
        self.damping[k] = min(0.9, 1.3 * self.damping[k])

    def run(self, steps: int, *, ellipsoid_steps: int = 0) -> tuple[float, ...]:
        """Alternate sweep order. Release the latest family's powers after warmup."""
        history = [self.loss]
        for iteration in range(steps):
            self._update_density()
            if iteration < 3:
                self._update_density()
            order = range(self.count)
            for k in order if iteration % 2 else order[::-1]:
                self._update_family(k, iteration < ellipsoid_steps and k == self.count - 1)
            history.append(self.loss)
        return tuple(history)
