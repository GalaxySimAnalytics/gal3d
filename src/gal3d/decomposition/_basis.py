"""Cubic nested superellipsoids parameterized by log geometric radius."""

import numpy as np
from scipy.interpolate import BSpline

from . import _kernels_cy

SLOPE_LIMIT = -1e-6
MIN_POWER = 1.01


class Basis:
    """Map the twelve independent control rows to the thirteen surface parameters.

    Radius t = log((abc)**(1/3)) fixes the sum of the log axes. Two nonnegative
    coordinates log(a/b) and log(b/c) fix their shape. The remaining rows hold
    log density, scaled center offsets, ZYX angles and the three convex powers.
    """

    def __init__(self) -> None:
        degree = 3
        self.start = float(np.log(0.055))
        self.stop = float(np.log(25.0))
        self.nodes = np.linspace(self.start, self.stop, 15)
        self.dt = float(self.nodes[1] - self.nodes[0])
        knots = np.pad(self.nodes, degree, mode="edge")
        self.n = len(knots) - degree - 1
        self.gre = np.array([knots[j + 1 : j + 4].mean() for j in range(self.n)])
        self.B = BSpline(knots, np.eye(self.n), degree)
        self.transform = np.zeros((13, 12))
        self.transform[:3, :2] = np.array([[2, 1], [-1, 1], [-1, -2]]) / 3.0
        self.transform[3:, 2:] = np.eye(10)
        self.scales = np.ones((12, self.n))
        self.scales[3:6] = np.exp(self.gre)
        self.slopes = np.diff(np.eye(self.n), axis=0) / np.diff(self.gre)[:, None]
        self.lower = np.full((12, self.n), -np.inf)
        self.lower[:2] = 0
        self.lower[9:] = MIN_POWER
        # Per-span powers of u=(t-t_left)/dt, in increasing order.
        u = np.linspace(0, 1, degree + 1)
        design = self.B(self.nodes[:-1, None] + self.dt * u)
        self._coeff = np.linalg.solve(np.vander(u, increasing=True), design)

    def physical(self, x: np.ndarray) -> np.ndarray:
        controls = self.transform @ (x * self.scales)
        controls[:3] += self.gre
        return controls

    def coeff(self, x: np.ndarray) -> np.ndarray:
        spans = self._coeff @ self.physical(x).T
        return np.ascontiguousarray(spans.transpose(0, 2, 1))

    def monotone(self, density: np.ndarray) -> np.ndarray:
        """Restore the minimum slope after unscaling a numerical QP step."""
        ramp = SLOPE_LIMIT * self.gre
        return np.minimum.accumulate(density - ramp, axis=-1) + ramp

    def certify(self, x: np.ndarray) -> None:
        """Check ordering, monotonicity and nesting across every continuous span."""
        if not np.isfinite(x).all() or np.any(x < self.lower - 1e-10):
            raise ValueError("Invalid shape or non-finite controls")
        if np.any(self.slopes @ x[2] > SLOPE_LIMIT + 1e-10):
            raise ValueError("Log density must strictly decrease throughout each family")
        passed = _kernels_cy.certify(self.coeff(x), self.dt, 11, 600_000)
        if not np.all(passed):
            raise ValueError(f"Could not certify strict nesting on spans {np.flatnonzero(~passed)}")
