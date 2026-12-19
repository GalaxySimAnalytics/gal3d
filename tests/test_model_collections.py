"""Selection and lookup contracts shared by fitted and user-supplied models."""

import numpy as np
import pytest

from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.result import FreeModel, ModelResult
from gal3d.shape import StructureCore


@pytest.fixture(params=["fitted", "free", "dict"])
def models(request):
    structure = StructureCore("RotateOnly", "Ellipsoid")
    rows = [structure.parameters.new(a=radius) for radius in (1, 2, 3)]
    if request.param == "dict":
        return FreeModel(structure, [dict(params) for params in rows])
    if request.param == "free":
        return FreeModel(structure, rows)
    fits = [ModelResult(structure, OptimizeResult(cost=10 * params["a"]), params) for params in rows]
    return fits[0] + fits[1] + fits[2]


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (slice(None, None, -1), [3, 2, 1]),
        ((1, 1, 0), [2, 2, 1]),
        ([2, 0], [3, 1]),
        (np.array([1, 2], dtype=np.int32), [2, 3]),
        (np.array([True, False, True]), [1, 3]),
        (slice(1, 1), []),
    ],
)
def test_selection_keeps_row_order_and_type(models, selector, expected):
    selected = models[selector]
    assert type(selected) is type(models)
    assert selected.structure is models.structure
    assert len(selected) == len(expected)
    assert list(selected.keys()) == (list(models.keys()) if expected else [])
    np.testing.assert_array_equal(selected["a"], expected)
    if isinstance(models, ModelResult):
        np.testing.assert_array_equal(selected.cost, np.multiply(expected, 10))
        np.testing.assert_array_equal(models.cost, [10, 20, 30])
    np.testing.assert_array_equal(models["a"], [1, 2, 3])


def test_combination_does_not_modify_inputs(models):
    left = models[:1]
    right = models[1:]
    combined = left + right
    np.testing.assert_array_equal(combined["a"], [1, 2, 3])
    np.testing.assert_array_equal(left["a"], [1])
    np.testing.assert_array_equal(right["a"], [2, 3])
    if isinstance(models, ModelResult):
        np.testing.assert_array_equal(combined.cost, [10, 20, 30])
        np.testing.assert_array_equal(left.cost, [10])


def test_lookup_contracts(models):
    assert models[-1].parameters["a"] == 3
    assert models.get("a") == [1, 2, 3]
    assert models.get("a", index=-1) == 3
    assert models.get("missing", default="sentinel") == "sentinel"
    with pytest.raises(KeyError, match="not found in parameter sets"):
        models["missing"]
    if isinstance(models, ModelResult):
        np.testing.assert_array_equal(models["a_err"], [0, 0, 0])
        with pytest.raises(IndexError):
            models.get("a", index=9)
    else:
        with pytest.raises(KeyError):
            models["a_err"]
        assert models.get("a", index=9, default="sentinel") == "sentinel"
