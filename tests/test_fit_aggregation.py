"""Fit-result accumulation for built-in workflows and plugin-defined additions."""

import numpy as np
import pytest

from gal3d.model_workflow.fit_workflow import FitWorkflowBase
from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.result import EmptyModelResult, FreeModel, ModelResult
from gal3d.shape import StructureCore
from gal3d.util.errors import FitDataError


def _result(radius, geometry="Ellipsoid", cls=ModelResult):
    structure = StructureCore("RotateOnly", geometry)
    return cls(structure, OptimizeResult(cost=radius / 2), structure.parameters.new(a=radius))


def _fit_sequence(*rows):
    workflow = FitWorkflowBase()

    def fit_one(obj, radius):
        row = rows[int(radius)]
        if isinstance(row, Exception):
            raise row
        return row

    workflow._fit_single = fit_one
    return workflow(None, range(len(rows)), progress=False, warm_start=False)


def test_fit_preserves_identity_for_single_success_and_empty_results():
    empty = EmptyModelResult()
    single = _result(2)
    assert isinstance(_fit_sequence(), EmptyModelResult)
    assert isinstance(_fit_sequence(FitDataError()), EmptyModelResult)
    assert _fit_sequence(FitDataError(), single, FitDataError()) is single
    assert _fit_sequence(empty, single, EmptyModelResult()) is single
    assert _fit_sequence(empty, EmptyModelResult()) is empty


def test_fit_preserves_grouped_rows_and_rejects_mismatched_structures():
    first = _result(1) + _result(2)
    final = _result(4)
    fitted = _fit_sequence(first, FitDataError(), _result(3), final)
    assert fitted.structure is first.structure
    np.testing.assert_array_equal(fitted["a"], [1, 2, 3, 4])
    np.testing.assert_array_equal(fitted.cost, [0.5, 1, 1.5, 2])
    with pytest.raises(ValueError, match="different structure"):
        _fit_sequence(first, final, _result(5, "Ellipsoid_S"))
    np.testing.assert_array_equal(first["a"], [1, 2])
    np.testing.assert_array_equal(final["a"], [4])


def test_custom_result_addition_remains_left_associative():
    calls = []

    class CustomResult(ModelResult):
        def __add__(self, other):
            calls.append(("left", other["a"][0]))
            return self

        def __radd__(self, other):
            calls.append(("right", other["a"][0]))
            return self

    custom = _result(2, cls=CustomResult)
    assert _fit_sequence(_result(1), custom, _result(3)) is custom
    assert calls == [("right", 1), ("left", 3)]


def test_custom_workflow_can_still_add_free_models():
    structure = StructureCore("RotateOnly", "Ellipsoid")
    first = FreeModel(structure, [{"a": 2}])
    next_model = FreeModel(structure, [{"a": 3}])
    fitted = _fit_sequence(first, next_model)
    assert isinstance(fitted, FreeModel)
    np.testing.assert_array_equal(fitted["a"], [2, 3])


def test_rejects_non_result_operands():
    row = _result(1)
    with pytest.raises(TypeError, match="42 is not a ModelResult type"):
        row + 42
    with pytest.raises(TypeError, match="42 is not a ModelResult type"):
        _fit_sequence(row, 42)


def test_sequence_does_not_copy_every_prefix(monkeypatch):
    copied_rows = []
    original = ModelResult.__copy__

    def counted_copy(result):
        copied_rows.append(len(result))
        return original(result)

    row = _result(1)
    monkeypatch.setattr(ModelResult, "__copy__", counted_copy)
    fitted = _fit_sequence(*([row] * 100))
    assert len(fitted) == 100
    assert len(row) == 1
    assert sum(copied_rows) <= len(fitted)
