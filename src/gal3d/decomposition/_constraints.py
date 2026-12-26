"""Feasible Gauss–Newton steps for a moving superellipsoid family."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import LinearConstraint, minimize

from . import _kernels_cy
from ._basis import SLOPE_LIMIT

if TYPE_CHECKING:
    from ._basis import Basis


def solve_qp(hessian: np.ndarray, gradient: np.ndarray, matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Minimize a strictly convex quadratic subject to matrix @ step >= rhs.

    Solve the small active part of the dual, adding the most violated constraint
    at each iteration. Degenerate or coincident planes fall back to a primal
    solve. The original nonlinear constraints are checked before accepting a step.
    """
    lengths = np.maximum(np.linalg.norm(matrix, axis=1), 1e-14)
    matrix = matrix / lengths[:, None]
    rhs = rhs / lengths
    chol = cho_factor(hessian)
    unconstrained = cho_solve(chol, -gradient)
    step = unconstrained
    active: list[int] = []

    def multipliers() -> tuple[np.ndarray, np.ndarray]:
        planes = matrix[active]
        directions = cho_solve(chol, planes.T)
        dual = np.linalg.solve(planes @ directions, rhs[active] - planes @ unconstrained)
        return directions, dual

    for _ in range(len(gradient)):
        slack = matrix @ step - rhs
        violated = int(np.argmin(slack))
        if slack[violated] >= -1e-11:
            return step
        if violated in active:
            break
        active.append(violated)
        try:
            directions, dual = multipliers()
            if np.min(dual) < 0:
                del active[int(np.argmin(dual))]
                if not active:
                    break
                directions, dual = multipliers()
                if np.min(dual) < 0:
                    break
        except np.linalg.LinAlgError:
            break
        step = unconstrained + directions @ dual

    # Local damping can vary by ten orders of magnitude across a family.
    # Solve the fallback problem in y = R @ step with R.T @ R = H, so the
    # objective is Euclidean projection and has unit curvature everywhere.
    upper = np.triu(chol[0])
    target = upper @ unconstrained
    planes = solve_triangular(upper, matrix.T, trans="T").T
    lengths = np.linalg.norm(planes, axis=1)
    keep = lengths > 0
    planes = planes[keep] / lengths[keep, None]
    offsets = rhs[keep] / lengths[keep]

    def objective(y: np.ndarray) -> tuple[float, np.ndarray]:
        diff = y - target
        return float(0.5 * (diff @ diff)), diff

    fit = minimize(
        objective,
        np.zeros_like(gradient),
        jac=True,
        method="SLSQP",
        constraints=LinearConstraint(planes, offsets, np.inf),
        options={"ftol": 1e-12, "maxiter": 120},
    )
    step = solve_triangular(upper, fit.x)
    if not fit.success or not np.isfinite(step).all() or np.any(matrix @ step < rhs - 1e-8):
        raise RuntimeError(f"Unable to determine a feasible quadratic step: {fit.message}")
    return step


def _speed(z: np.ndarray, derivative: np.ndarray, weights: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Outward speed proxy -dF/dt on F=1 at fixed simplex coordinates.

    Keep the expression analytic in the surface parameters for complex-step
    differentiation. The weights are the absolute axis coordinates to power p.
    """
    cz, cy, cx = (np.cos(z[..., i]) for i in (7, 8, 9))
    sz, sy, sx = (np.sin(z[..., i]) for i in (7, 8, 9))
    dx, dy, dz = (derivative[..., i] for i in (4, 5, 6))
    vx = cz * dx + sz * dy
    vy = cz * dy - sz * dx
    vz = sy * vx + cy * dz
    velocity = np.stack([cy * vx - sy * dz, cx * vy + sx * vz, -sx * vy + cx * vz], axis=-1) * np.exp(-z[..., :3])
    yaw, pitch, roll = (derivative[..., i] for i in (7, 8, 9))
    angular = np.stack([roll - sy * yaw, cx * pitch + sx * cy * yaw, -sx * pitch + cx * cy * yaw], axis=-1)
    powers = z[..., 10:]
    log_w = np.log(np.maximum(weights, 1e-200))
    pos = np.exp(log_w / powers) * signs
    normal = powers * weights / pos
    expansion = (powers * derivative[..., :3] - log_w * derivative[..., 10:] / powers) * weights
    i, j = [1, 2, 0], [2, 0, 1]
    ratio = np.exp(z[..., j] - z[..., i])
    torque = ratio * normal[..., i] * pos[..., j] - normal[..., j] * pos[..., i] / ratio
    return (expansion + velocity * normal - angular * torque).sum(axis=-1)


def _speed_planes(basis: Basis, x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Differentiate speeds with respect to both the spline and its derivative."""
    t = basis.start + cuts[:, 0] * basis.dt
    design = basis.B(t)
    derivative = basis.B(t, 1)
    controls = basis.physical(x).T
    dz = 1e-20j * np.eye(26)
    grad = (
        _speed(
            (design @ controls)[:, None, :] + dz[None, :, :13],
            (derivative @ controls)[:, None, :] + dz[None, :, 13:],
            cuts[:, None, 2:5],
            cuts[:, None, 5:8],
        ).imag
        / 1e-20
    )
    jac = (
        (grad[:, :13] @ basis.transform)[:, :, None] * design[:, None, :]
        + (grad[:, 13:] @ basis.transform)[:, :, None] * derivative[:, None, :]
    ) * basis.scales
    return jac.reshape(len(cuts), -1)


# These are increments in the twelve control coordinates, never a radial penalty.
_STEP = np.array([0.26, 0.31, 0.51, 0.079, 0.079, 0.056, 0.29, 0.090, 0.090, 0.65, 0.65, 0.65])
_MARGIN = 0.05


def geometry_step(
    basis: Basis,
    x: np.ndarray,
    hessian: np.ndarray,
    gradient: np.ndarray,
    damping: float,
    local: np.ndarray,
    ellipsoid: bool,
) -> np.ndarray:
    """Solve a linearized subproblem, adding planes near tight directions."""
    n = (9 if ellipsoid else 12) * basis.n
    limit = np.repeat(_STEP, basis.n)[:n]
    h = hessian[:n, :n].copy()
    scale = np.sqrt(np.maximum(h.diagonal(), 3e-5 / limit**2))
    # Shrink proposals only near failed spans. Never freeze a block of controls.
    penalty = np.broadcast_to(local, x.shape).copy()
    penalty[2] = 0
    h /= scale[:, None] * scale
    h.flat[:: n + 1] += damping + 10 ** penalty.ravel()[:n] - 1
    lo = np.maximum((basis.lower - x).ravel()[:n], -limit)
    slopes = np.zeros((basis.n - 1, n))
    slopes[:, 2 * basis.n : 3 * basis.n] = -basis.slopes
    mat = np.vstack([np.eye(n), -np.eye(n), slopes])
    rhs = np.r_[lo * scale, -limit * scale, basis.slopes @ x[2] - SLOPE_LIMIT]
    mat[2 * n :] /= scale
    delta = np.zeros_like(x)
    for trial in range(4):
        current = x + delta
        cuts = _kernels_cy.witness(basis.coeff(current), basis.dt, _MARGIN * (1.65 if trial == 0 else 0.86), 12, 10)
        if len(cuts):
            planes = _speed_planes(basis, current, cuts)[:, :n]
            # The feasible origin remains available even when a trial-plane
            # approximation is inaccurate far away from its expansion point.
            offset = _MARGIN - cuts[:, 1] + planes @ delta.ravel()[:n]
            mat = np.vstack([mat, planes / scale])
            rhs = np.r_[rhs, np.minimum(offset, 0.0)]
        elif trial:
            break
        delta.flat[:n] = solve_qp(h, gradient[:n] / scale, mat, rhs) / scale
    return delta
