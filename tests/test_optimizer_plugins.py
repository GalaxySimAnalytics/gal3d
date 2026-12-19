"""Shared optimizer contracts, exercised with the real available backends."""

from inspect import signature

import numpy as np
import pytest
from scipy.optimize import Bounds

from gal3d.optimization.optimizer import Optimizer, OptimizerBase
from gal3d.optimization.parameter import Parameter, Parameters


@pytest.fixture(
    params=[
        ("scipy", "OptimizerScipy", "Powell"),
        ("lmfit", "OptimizerLMFit", "least_squares"),
        ("nlopt", "OptimizerNLopt", "LN_NELDERMEAD"),
        ("optimagic", "OptimizerOptimagic", "scipy_lbfgsb"),
    ]
)
def optimizer(request):
    package, plugin, algorithm = request.param
    if package != "scipy":
        pytest.importorskip(package)
    return Optimizer.get_plugin(plugin)(algorithm)


def test_options_and_validation(optimizer):
    cls = type(optimizer)
    assert signature(cls) == signature(OptimizerBase)
    with pytest.raises(ValueError, match="not a valid algorithm"):
        cls("unknown")
    optimizer.set_options(limit=1)
    assert cls(optimizer.algo_name).algo_options == {}
    configured = cls(algorithm=optimizer.algo_name, algo_options={"limit": 2})
    assert configured.algo_options == {"limit": 2}


def test_fit_binds_objective_arguments_and_preserves_parameters(optimizer):
    def objective(x, target, *, weight):
        return weight * (x[0] - target) ** 2

    params = Parameters(radius=Parameter(0.25, lb=0, ub=4))
    result = optimizer.fit(objective, params, func_args=(1.5,), func_kwargs={"weight": 2})
    assert result.start_fun == pytest.approx(3.125)
    assert list(result.params) == ["radius"]
    radius = result.params["radius"]
    assert radius == pytest.approx(1.5, abs=0.005)
    assert (radius.lb, radius.ub) == (0, 4)
    assert params["radius"] == 0.25


def test_direct_fitting_defaults(optimizer):
    result = optimizer.fitting(lambda x: (x[0] - 1.5) ** 2, x0=np.array([0.25]), bounds=Bounds([0], [4]))
    assert result.start_fun == pytest.approx(1.5625)
    assert result.params["param_0"] == pytest.approx(1.5, abs=0.005)


def test_scipy_least_squares_keeps_residual_vector_and_constraints():
    params = Parameters(radius=Parameter(0.25, lb=0, ub=4), diameter=0.5)
    params.add_equal_constraints(diameter=lambda p: 2 * p["radius"])

    def residual(x, *, expected):
        return np.asarray(x) - expected

    optimizer = Optimizer.get_plugin("OptimizerScipy")("trf")
    result = optimizer.fit(residual, params, func_kwargs={"expected": np.array([1.5, 3])})
    np.testing.assert_array_equal(result.start_fun, [-1.25, -2.5])
    np.testing.assert_allclose(result.fun, [0, 0], atol=1e-7)
    assert result.params["radius"] == pytest.approx(1.5)
    assert "diameter" not in result.params
