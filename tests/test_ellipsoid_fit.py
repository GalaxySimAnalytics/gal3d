"""Optimizer-facing contracts for the one- and two-stage isodensity fits."""

from types import SimpleNamespace

import numpy as np
import pytest

from gal3d.model_workflow.fit_workflow_plugins import EllipsoidFitWorkflow
from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.parameter import ParameterDict
from gal3d.shape import Structure3D


class RecordingOptimizer:
    def __init__(self):
        self.inputs = []

    def fit(self, fun, params, func_kwargs):
        assert list(func_kwargs) == ["pos"]
        self.inputs.append(params.deepcopy())
        values = ParameterDict(params)
        values["a"] += 0.1
        if "ang1" in values:
            values.update(ang1=0.2, eps_ab=0.45, eps_bc=0.6)
        return OptimizeResult(params=values, cost=len(self.inputs))


def analyzer(geometry):
    def generate(radius, for_fit):
        assert for_fit
        return {"pos": np.zeros((12, 3)), "info": {"parameter": 9.0}}

    return SimpleNamespace(
        structure=Structure3D("ShiftEuler", geometry, "sums_dev_rscale", "isodensity_curve_dcall"),
        field=SimpleNamespace(rays=SimpleNamespace(num=12), generate=generate),
        optimizer=RecordingOptimizer(),
    )


@pytest.mark.parametrize("geometry", ["Ellipsoid", "Ellipsoid_S"])
def test_single_fit_applies_bounds_seed_and_metadata(geometry):
    obj = analyzer(geometry)
    seed = {"a": 15, "x": 1, "y": 0.1, "z": 0, "eps_ab": 0.02, "eps_bc": 0.5}
    if geometry == "Ellipsoid_S":
        seed["sa"] = 0.3
    result = EllipsoidFitWorkflow()(
        obj,
        3.0,
        single_fit=True,
        init_parameters=seed,
        var_a=0.25,
        upper_bounds={"a": 4, "unknown": 0},
        lower_bounds={"x": -0.1},
    )
    (params,) = obj.optimizer.inputs
    assert params["a"] == 3.0
    assert (params["a"].lb, params["a"].ub) == (2.25, 4)
    assert params["x"] == 0.0  # Outlying initial center component discarded.
    assert (params["x"].lb, params["x"].ub) == pytest.approx((-0.1, 0.3))
    assert params["y"] == 0.1
    assert (params["eps_ab"], params["eps_bc"]) == (0.1, 0.5)
    if geometry == "Ellipsoid_S":
        assert params["sa"] == 0.3
    assert result["a"][0] == pytest.approx(3.1)
    assert result["parameter"][0] == 9.0
    np.testing.assert_array_equal(result["data"][0], np.zeros((12, 3)))
    assert obj.structure.parameters["a"].ub == np.inf


@pytest.mark.parametrize("fix_eps", [False, True])
def test_two_stage_fit_preserves_constraints_and_restores_only_temporary_ones(fix_eps):
    obj = analyzer("Ellipsoid_S")
    obj.structure.parameters.fix_parameters(ang3=0.25)
    obj.structure.parameters["ang2"].ub = 0.5
    seed = {"eps_ab": 0.02, "eps_bc": 0.03, "sa": 0.3, "sb": 2.0, "sc": 1.2, "extra": 2}
    result = EllipsoidFitWorkflow()(
        obj,
        3.0,
        fix_eps=fix_eps,
        var_cen=0,
        init_parameters=seed,
        lower_bounds={"a": 2.3},
        upper_bounds={"a": 3.5, "sb": 1.95},
    )
    first, second = obj.optimizer.inputs
    assert (first["a"].lb, first["a"].ub) == (2.3, 3.5)
    assert first["ang2"].ub == 0.5
    assert set(first.constraint_keys()) == {"x", "y", "z", "ang3"}
    assert "sa" not in first
    assert "parameter" not in first.info_keys()
    assert second["parameter"] == 9.0
    assert second["ang1"] == 0.2
    assert second["a"] == pytest.approx(3.1)
    assert (second["sa"], second["sb"], second["sc"]) == (0.5, 1.9, 1.2)
    assert second["sb"].ub == 1.95
    if fix_eps:
        assert set(second) == {"a", "sa", "sb", "sc"}
        assert (second["eps_ab"], second["eps_bc"]) == (0.45, 0.6)
    else:
        # Free ellipticities start from the caller's seed.
        assert set(second) == {"a", "eps_ab", "eps_bc", "sa", "sb", "sc"}
        assert (second["eps_ab"], second["eps_bc"]) == (0.02, 0.03)
    assert result.cost[0] == 2
    assert result["a"][0] == pytest.approx(3.2)
    assert result["ang3"][0] == 0.25
    assert set(result.keys()) == set(obj.structure.parameters) - {"x", "y", "z"}
    assert result["eps_ab"][0] == (0.45 if fix_eps else 0.02)


def test_single_fit_retains_equal_bounds_for_zero_center_variation():
    obj = analyzer("Ellipsoid")
    EllipsoidFitWorkflow()(obj, 3.0, var_cen=0)
    (params,) = obj.optimizer.inputs
    for name in ("x", "y", "z"):
        assert (params[name].lb, params[name].ub) == (0, 0)
    with pytest.raises(KeyError, match="unknown"):
        EllipsoidFitWorkflow()(obj, 3.0, init_parameters={"unknown": 1})


def test_free_ellipticity_rejects_conflicting_constraint():
    obj = analyzer("Ellipsoid_S")
    obj.structure.parameters.fix_parameters(eps_ab=0.3)
    with pytest.raises(KeyError, match="eps_ab"):
        EllipsoidFitWorkflow()(obj, 3.0, fix_eps=False)


def test_fit_objective_and_parameter_ownership():
    structure = analyzer("Ellipsoid_S").structure
    structure.parameters["ang2"].ub = 0.5
    structure.parameters.add_equal_constraints(ang3=lambda p: 2 * p["ang2"])
    structure.parameters.fix_parameters(sc=1.5)
    structure.parameters.add_info(sample=123)

    objective, params = structure.prepare_fit(geometry="Ellipsoid")
    assert objective.__self__.geometry_name == "Ellipsoid"
    assert objective.__self__.coordinate_name == structure.coordinate_name
    assert objective.__name__ == structure.error_method_name
    assert objective.__self__.error_func_name == structure.error_func_name
    assert params["ang2"].ub == 0.5
    assert set(params.constraint_keys()) == {"ang3"}
    assert "sample" not in params.info_keys()
    params["ang2"] = 0.2
    assert params["ang3"] == pytest.approx(0.4)
    params["ang2"].ub = 0.3
    assert structure.parameters["ang2"].ub == 0.5

    objective, params = structure.prepare_fit()
    assert objective.__self__ is structure
    assert params["sample"] == 123
    assert params["sc"] == 1.5
    params["ang2"].ub = 0.1
    assert structure.parameters["ang2"].ub == 0.5
