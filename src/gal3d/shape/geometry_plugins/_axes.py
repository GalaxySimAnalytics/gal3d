"""Shared axes of ordinary and shaped ellipsoids, independent of their surface kernels."""

from types import MappingProxyType

import numpy as np

from gal3d.optimization.parameter import ConstrainedParameterDict, Parameters

LOWER = {"a": 0.1, "eps_ab": 0.001, "eps_bc": 0.001}
UPPER = {"a": np.inf, "eps_ab": 0.999, "eps_bc": 0.999}
LABELS = {"a": "a", "eps_ab": r"\epsilon_{ab}", "eps_bc": r"\epsilon_{bc}", "eps_ac": r"\epsilon_{ac}"}
DEFAULTS = MappingProxyType({"a": 3.0, "eps_ab": 0.2, "eps_bc": 0.5})


def estimate(pos: np.ndarray) -> dict[str, float]:
    a = np.percentile(np.abs(pos[:, 0]), 95)
    b = np.percentile(np.abs(pos[:, 1]), 95)
    c = np.percentile(np.abs(pos[:, 2]), 95)

    return {"a": a, "eps_ab": 1 - b / a, "eps_bc": 1 - c / b}


def minor_axes(a: float, eps_ab: float, eps_bc: float) -> tuple[float, float]:
    b = a * (1 - eps_ab)
    return b, b * (1 - eps_bc)


def latex(parameters: Parameters) -> str:
    b = parameters["b"]
    c = parameters["c"]
    return rf" b = a(1 - \epsilon_{{ab}})={b:.2f},\ c = b(1 - \epsilon_{{bc}})={c:.2f}"


def eps_ab(params):
    return 1.0 - params["b"] / params["a"]


def eps_bc(params):
    return 1.0 - params["c"] / params["b"]


def eps_ac(params):
    return 1.0 - params["c"] / params["a"]


def T(params):
    return (params["a"] ** 2 - params["b"] ** 2) / (params["a"] ** 2 - params["c"] ** 2)


def _specified(params: dict, name: str) -> bool:
    # Includes equality rules. Derived keys can depend on the axis being computed.
    return name in params or (isinstance(params, ConstrainedParameterDict) and name in params.constraint_keys())


def b(params):
    if _specified(params, "eps_ab"):
        return params["a"] * (1 - params["eps_ab"])
    else:
        return params["c"] / (1 - params["eps_bc"])


def c(params):
    if _specified(params, "eps_bc"):
        return params["b"] * (1 - params["eps_bc"])
    else:
        return params["a"] * (1 - params["eps_ac"])


def a(params):
    if _specified(params, "eps_ab"):
        return params["b"] / (1 - params["eps_ab"])
    else:
        return params["c"] / (1 - params["eps_ac"])


def eps_ac_err(params):
    eps_ab = params["eps_ab"]
    eps_bc = params["eps_bc"]
    return np.sqrt((1.0 - eps_bc) ** 2 * eps_ab.err**2 + (1.0 - eps_ab) ** 2 * eps_bc.err**2)


def T_err(params):
    eps_ab = params["eps_ab"]
    eps_bc = params["eps_bc"]
    p = 1 - eps_ab
    r = 1 - eps_bc
    q = p * r
    N = 1 - p * p
    D = 1 - q * q

    dT_deab = 2.0 * p / D - (2.0 * N * p * r**2) / (D**2)
    dT_debc = -(2.0 * N * p**2 * r) / (D**2)

    return np.sqrt((dT_deab**2) * (eps_ab.err**2) + (dT_debc**2) * (eps_bc.err**2))


DERIVED = (eps_ab, eps_bc, eps_ac, T, b, c, a, eps_ac_err, T_err)
