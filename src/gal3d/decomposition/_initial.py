"""Initialize the first family by fitting one global ellipsoid to the density field."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._basis import SLOPE_LIMIT
from ._constraints import solve_qp

if TYPE_CHECKING:
    from ._basis import Basis


def _radius(xyz: np.ndarray, shape: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log geometric radius and its derivatives in double-angle coordinates.

    Write e = log(a/b), h = log(sqrt(ab)/c). The two planar coordinates
    e cos(2 PA) and e sin(2 PA) remain well-defined at circularity.
    """
    e = np.hypot(shape[0], shape[1])
    angle = np.arctan2(shape[1], shape[0])
    h = shape[2]
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    u = c * xyz[:, 0] + s * xyz[:, 1]
    v = c * xyz[:, 1] - s * xyz[:, 0]
    planar = np.exp(-2 * h / 3)
    x2 = u**2 * planar * np.exp(-e)
    y2 = v**2 * planar * np.exp(e)
    z2 = xyz[:, 2] ** 2 * np.exp(4 * h / 3)
    r2 = np.maximum(x2 + y2 + z2, np.finfo(float).tiny)

    # Half the derivative of r^2 with respect to e and to planar motion
    # perpendicular to the current ellipticity vector. The second expression
    # uses the continuous limit of sinh(e)/e at e = 0.
    radial = (y2 - x2) / 2
    transverse = -u * v * planar * (np.sinh(e) / e if e else 1.0)
    c, s = np.cos(angle), np.sin(angle)
    jac = np.column_stack((c * radial - s * transverse, s * radial + c * transverse, (2 * z2 - x2 - y2) / 3))
    return 0.5 * np.log(r2), jac / r2[:, None]


def _seed(basis: Basis, xyz: np.ndarray, log_rho: np.ndarray) -> np.ndarray:
    """Start from b/a = 0.8, c/a = 0.45 and local medians of log density."""
    shape = np.array([-np.log(0.8), 0.0, np.log(np.sqrt(0.8) / 0.45)])
    t, _ = _radius(xyz, shape)
    radii = np.linspace(basis.start, np.log(15), 110)
    t = np.clip(t, radii[0], radii[-1])
    medians = np.full(len(radii), np.nan)
    for j, radius in enumerate(radii):
        sample = log_rho[np.abs(t - radius) < 0.23]
        if len(sample):
            medians[j] = np.median(sample)
    valid = np.isfinite(medians)
    density = np.interp(basis.gre, radii[valid], medians[valid])
    density[-2:] = density[-3] - 4 * (basis.gre[-2:] - basis.gre[-3])
    density = np.minimum.accumulate(density + 0.05 * basis.gre) - 0.05 * basis.gre
    return np.r_[shape, density]


def _evaluate(
    basis: Basis, points: np.ndarray, log_rho: np.ndarray, state: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate the volume-weighted log loss, gradient and Gauss-Newton matrix."""
    t, dt = _radius(points[:, :3], state[:3])
    inside = np.clip(t, basis.start, basis.stop)
    design = basis.B(inside)
    value = design @ state[3:]
    slope = basis.B(inside, 1) @ state[3:]
    # Continue the density at both ends exactly as in the implicit kernel.
    left = t < basis.start
    core = np.exp(2 * (t[left] - basis.start))
    value[left] += 0.035 * (1 - core)
    slope[left] = -0.07 * core
    right = t > basis.stop
    value[right] -= 4.5 * (t[right] - basis.stop)
    slope[right] = -4.5

    weights = points[:, 3]
    residual = value - log_rho
    jac = np.column_stack((dt * slope[:, None], design))
    weighted = (2 * weights[:, None]) * jac
    return float(weights @ (residual**2)), residual @ weighted, weighted.T @ jac


def initial_controls(basis: Basis, points: np.ndarray) -> np.ndarray:
    """Fit common axis ratios and position angle plus a strictly decreasing density.

    These ellipsoids are concentric and homothetic, so only axis ordering and
    monotonicity need checking before the full radial geometry is released.
    """
    log_rho = np.log(points[:, 4])
    state = _seed(basis, points[:, :3], log_rho)
    loss, gradient, hessian = _evaluate(basis, points, log_rho, state)
    limit = np.r_[0.55, 0.55, 0.6, np.full(basis.n, 1.5)]
    eye = np.eye(len(state))
    constraints = np.vstack((np.pad(-basis.slopes, ((0, 0), (3, 0))), eye, -eye))
    damping = 1e-3
    for _ in range(24):
        rhs = np.r_[np.minimum(basis.slopes @ state[3:] - SLOPE_LIMIT, 0.0), -limit, -limit]
        scale = np.sqrt(np.maximum(hessian.diagonal(), 1e-12 / limit**2))
        normal = hessian / scale[:, None] / scale + damping * eye
        step = solve_qp(normal, gradient / scale, constraints / scale, rhs) / scale
        descent = -gradient @ step
        if descent <= 1e-13:
            break
        alpha = 1.0
        for _ in range(18):
            trial = state + alpha * step
            if trial[2] >= 0.5 * np.hypot(trial[0], trial[1]):
                # Undo small feasibility errors after unscaling weakly observed columns.
                trial[3:] = basis.monotone(trial[3:])
                value, grad, normal = _evaluate(basis, points, log_rho, trial)
                if value <= loss - 1e-4 * alpha * descent:
                    state, loss, gradient, hessian = trial, value, grad, normal
                    break
            alpha *= 0.5
        else:
            break
        damping = max(1e-8, damping * 0.35) if alpha >= 0.5 else min(5.0, damping * 2)

    controls = np.zeros((12, basis.n))
    controls[0] = np.hypot(state[0], state[1])
    controls[1] = state[2] - 0.5 * controls[0]
    controls[2] = state[3:]
    controls[6] = 0.5 * np.arctan2(state[1], state[0])
    controls[9:] = 2.0
    basis.certify(controls)
    return controls
