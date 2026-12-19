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


def test_display_truncates_consistently_and_preserves_row_ids(models):
    model = models + models + models + models
    text = repr(model)
    html = model._repr_html_()
    assert "[12 rows" in text and "⋮" in text
    assert "showing first 5 and last 5 of 12 rows" in html
    assert "<td class='mr-col-rowid'>4</td>" in html
    assert "<td class='mr-col-rowid'>5</td>" not in html
    assert "<td class='mr-col-rowid'>7</td>" in html
    assert "⋮" not in repr(model[:10])
    assert "⋮" not in repr(model.head(11))
    assert "showing all 11 rows" in model.tail(11)._repr_html_()
    assert "showing first" in model.tail(11, show_all=False)._repr_html_()
    assert "(empty)" in model[:0]._repr_html_()
    assert "(empty)" in repr(model[:0])


def test_display_distinguishes_fitted_errors_and_html_escapes_labels():
    structure = StructureCore("RotateOnly", "Ellipsoid")
    params = structure.parameters.new(a=1)
    params["a"].err = 0.25
    fitted = ModelResult(structure, OptimizeResult(cost=1e6), params)
    free = FreeModel(structure, [params])
    for display in (repr(fitted), fitted._repr_html_()):
        assert "1.000±0.250" in display
        assert "1.000e+06" in display
    assert "±" not in repr(free)
    assert "&lt;x&gt;" in FreeModel(structure, [{"<x>": 1}])._repr_html_()


@pytest.mark.parametrize("render", [repr, ModelResult._repr_html_])
def test_display_reads_only_visible_costs(render):
    class Counted(OptimizeResult):
        reads = 0

        @property
        def cost(self):
            type(self).reads += 1
            return 1.0

    structure = StructureCore("RotateOnly", "Ellipsoid")
    row = ModelResult(structure, Counted(), structure.parameters)
    many = row[[0] * 100]
    render(many)
    assert Counted.reads == 10
    Counted.reads = 0
    render(many.head(100))
    assert Counted.reads == 100


def test_display_formats_zero_dimensional_cost_like_a_scalar():
    structure = StructureCore("RotateOnly", "Ellipsoid")
    scalar = ModelResult(structure, OptimizeResult(cost=1.5), structure.parameters)
    array = ModelResult(structure, OptimizeResult(cost=np.array(1.5)), structure.parameters)
    assert repr(array) == repr(scalar)
    assert array._repr_html_() == scalar._repr_html_()


def test_display_respects_an_overridden_cost_property():
    class ScaledCost(ModelResult):
        @property
        def cost(self):
            return 100 * super().cost

    structure = StructureCore("RotateOnly", "Ellipsoid")
    row = ScaledCost(structure, OptimizeResult(cost=2.5), structure.parameters)
    assert "250.000" in repr(row)
    assert "250.000" in row._repr_html_()


def test_display_accepts_results_without_a_cost():
    structure = StructureCore("RotateOnly", "Ellipsoid")
    row = ModelResult(structure, OptimizeResult(success=True), structure.parameters)
    assert "—" in repr(row)
    assert "—" in row._repr_html_()
