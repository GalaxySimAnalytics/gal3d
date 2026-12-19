import importlib

import numpy as np
import pytest

import gal3d.shape.geometry_plugins.ellipsoid as ellipsoid_module
import gal3d.shape.geometry_plugins.ellipsoid_s as ellipsoid_s_module
from gal3d.configuration import config
from gal3d.shape import geometry_plugins
from gal3d.shape.geometry_plugins import Ellipsoid, Ellipsoid_S


def surface_points(a=2.0, eps_ab=0.25, eps_bc=1.0 / 3.0):
    b = a * (1.0 - eps_ab)
    c = b * (1.0 - eps_bc)
    return np.array([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]])


class TestGeometryPluginPackage:
    def test_exports_and_reload(self):
        assert geometry_plugins.__all__ == ["Ellipsoid", "Ellipsoid_S"]
        assert geometry_plugins.Ellipsoid is Ellipsoid
        assert geometry_plugins.Ellipsoid_S is Ellipsoid_S
        reloaded = importlib.reload(geometry_plugins)
        assert reloaded.Ellipsoid is Ellipsoid


class TestEllipsoidPlugin:
    def test_geometry_methods_quick_methods_and_latex(self):
        geom = Ellipsoid(a=2.0, eps_ab=0.25, eps_bc=1.0 / 3.0)
        points = surface_points()

        np.testing.assert_allclose(geom(points), np.ones(3), atol=1e-12)
        assert len(geom.jacobian(points)) == 6

        ray_points, ray_dist, ray_radius = geom.ray_intersect(points * 2.0)
        np.testing.assert_allclose(ray_points, points, atol=1e-12)
        assert ray_dist.shape == (3,)
        assert ray_radius.shape == (3,)
        np.testing.assert_allclose(geom.f_ray_d(points), np.ones(3), atol=1e-12)
        assert geom.area_factor(points).shape == (3,)

        line_values = geom.line_intersect([[-3.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]])
        assert line_values.shape == (1, 2)
        assert np.any(line_values > 0.0)

        quick_value, quick_radius = Ellipsoid.quick_call(2.0, 0.25, 1.0 / 3.0, points)
        np.testing.assert_allclose(quick_value, np.ones(3), atol=1e-12)
        assert quick_radius.shape == (3,)
        np.testing.assert_allclose(Ellipsoid.quick_f_ray_d(2.0, 0.25, 1.0 / 3.0, points)[0], np.ones(3), atol=1e-12)
        assert Ellipsoid.quick_ray_dist(2.0, 0.25, 1.0 / 3.0, points)[0].shape == (3,)
        assert Ellipsoid.quick_area_factor(2.0, 0.25, 1.0 / 3.0, points).shape == (3,)
        line_start = np.array([[-3.0, 0.0, 0.0]])
        line_end = np.array([[3.0, 0.0, 0.0]])
        assert Ellipsoid.quick_line_intersect(2.0, 0.25, 1.0 / 3.0, line_start, line_end).shape == (1, 2)
        assert len(Ellipsoid.quick_jacobian(2.0, 1.5, 1.0, points)) == 6

        assert Ellipsoid.default_parameters()["a"] == 3.0
        estimated = Ellipsoid.estimate_parameters(points)
        assert estimated["a"] == pytest.approx(1.8)
        assert "epsilon" in Ellipsoid.PNlatex()["eps_ab"]
        assert "frac" in geom._latex_equation
        assert "epsilon" in geom._latex_other

    def test_derived_parameters_and_fallback_branches(self):
        geom = Ellipsoid(a=2.0, eps_ab=0.25, eps_bc=1.0 / 3.0)
        geom.parameters["eps_ab"].err = 0.01
        geom.parameters["eps_bc"].err = 0.02
        assert geom.parameters["b"] == pytest.approx(1.5)
        assert geom.parameters["c"] == pytest.approx(1.0)
        assert geom.parameters["eps_ac"] == pytest.approx(0.5)
        assert geom.parameters["eps_ac_s"] == pytest.approx(0.5)
        assert geom.parameters["T"] == pytest.approx((4.0 - 2.25) / (4.0 - 1.0))
        assert geom.parameters["eps_ac_err"] > 0.0
        assert geom.parameters["T_err"] > 0.0

        assert ellipsoid_module.b({"c": 1.0, "eps_bc": 0.5}) == pytest.approx(2.0)
        assert ellipsoid_module.c({"a": 2.0, "eps_ac": 0.5}) == pytest.approx(1.0)
        assert ellipsoid_module.a({"c": 1.0, "eps_ac": 0.5}) == pytest.approx(2.0)


class TestEllipsoidSPlugin:
    def test_shaped_geometry_methods_and_quick_methods(self):
        geom = Ellipsoid_S(a=2.0, eps_ab=0.25, eps_bc=1.0 / 3.0, sa=1.0, sb=1.0, sc=1.0)
        points = surface_points()

        np.testing.assert_allclose(geom(points), np.ones(3), atol=1e-10)
        assert len(geom.jacobian(points)) == 9
        ray_points, ray_dist, ray_radius = geom.ray_intersect(points * 2.0)
        np.testing.assert_allclose(ray_points, points, atol=1e-10)
        assert ray_dist.shape == (3,)
        assert ray_radius.shape == (3,)
        np.testing.assert_allclose(geom.f_ray_d(points), np.ones(3), atol=1e-10)
        assert geom.area_factor(points).shape == (3,)
        assert geom.line_intersect([[-3.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]).shape == (1, 2)

        quick_value, quick_radius = Ellipsoid_S.quick_call(2.0, 0.25, 1.0 / 3.0, 1.0, 1.0, 1.0, points)
        np.testing.assert_allclose(quick_value, np.ones(3), atol=1e-10)
        assert quick_radius.shape == (3,)
        np.testing.assert_allclose(
            Ellipsoid_S.quick_f_ray_d(2.0, 0.25, 1.0 / 3.0, 1.0, 1.0, 1.0, points)[0], np.ones(3), atol=1e-10
        )
        assert Ellipsoid_S.quick_ray_dist(2.0, 0.25, 1.0 / 3.0, 1.0, 1.0, 1.0, points)[0].shape == (3,)
        assert Ellipsoid_S.quick_area_factor(2.0, 0.25, 1.0 / 3.0, 1.0, 1.0, 1.0, points).shape == (3,)
        line_start = np.array([[-3.0, 0.0, 0.0]])
        line_end = np.array([[3.0, 0.0, 0.0]])
        assert Ellipsoid_S.quick_line_intersect(2.0, 0.25, 1.0 / 3.0, 1.0, 1.0, 1.0, line_start, line_end).shape == (
            1,
            2,
        )
        assert len(Ellipsoid_S.quick_jacobian(2.0, 1.5, 1.0, 1.0, 1.0, 1.0, points)) == 9

        assert Ellipsoid_S.default_parameters()["sa"] == 1.0
        estimated = Ellipsoid_S.estimate_parameters(points)
        assert estimated["sa"] == 1.0
        assert estimated["a"] == pytest.approx(1.8)
        assert geom._name == "SuperEllipsoid"
        assert "S_a" in Ellipsoid_S.PNlatex()["sa"]
        assert "frac" in geom._latex_equation
        assert "epsilon" in geom._latex_other

    def test_derived_parameters_cache_and_fallback_branches(self):
        old_n = config.ellipsoid_s.EpsTableN
        ellipsoid_s_module.reset_I_interp_cache()
        config.ellipsoid_s.EpsTableN = 3
        try:
            geom = Ellipsoid_S(a=2.0, eps_ab=0.25, eps_bc=1.0 / 3.0, sa=1.0, sb=1.0, sc=1.0)
            geom.parameters["eps_ab"].err = 0.01
            geom.parameters["eps_bc"].err = 0.02
            assert geom.parameters["b"] == pytest.approx(1.5)
            assert geom.parameters["c"] == pytest.approx(1.0)
            assert geom.parameters["eps_ac"] == pytest.approx(0.5)
            assert geom.parameters["T"] == pytest.approx((4.0 - 2.25) / (4.0 - 1.0))
            assert geom.parameters["eps_ac_err"] > 0.0
            assert geom.parameters["T_err"] > 0.0
            assert 0.0 <= geom.parameters["eps_ac_s"] <= 1.0

            sa_grid, sc_grid, values, interpolator = ellipsoid_s_module._build_I_table(2)
            assert sa_grid.shape == (2,)
            assert sc_grid.shape == (2,)
            assert values.shape == (2, 2)
            assert float(interpolator([[1.0, 1.0]])[0]) > 0.0
            assert ellipsoid_s_module._get_I_interp() is ellipsoid_s_module._I_interp_for_n(3)
        finally:
            config.ellipsoid_s.EpsTableN = old_n
            ellipsoid_s_module.reset_I_interp_cache()

        assert ellipsoid_s_module.b({"c": 1.0, "eps_bc": 0.5}) == pytest.approx(2.0)
        assert ellipsoid_s_module.c({"a": 2.0, "eps_ac": 0.5}) == pytest.approx(1.0)
        assert ellipsoid_s_module.a({"c": 1.0, "eps_ac": 0.5}) == pytest.approx(2.0)


def test_axis_contract_is_identical_but_shape_correction_is_specific():
    ellipsoid = Ellipsoid.default_parameters()
    shaped = Ellipsoid_S.default_parameters()
    assert Ellipsoid.PN == ("a", "eps_ab", "eps_bc")
    assert Ellipsoid_S.PN == (*Ellipsoid.PN, "sa", "sb", "sc")
    assert Ellipsoid.LB is not Ellipsoid_S.LB
    assert Ellipsoid.UB is not Ellipsoid_S.UB
    for key in Ellipsoid.PN:
        assert ellipsoid[key] == shaped[key]
        assert (ellipsoid[key].lb, ellipsoid[key].ub) == (shaped[key].lb, shaped[key].ub)
    for key in ("eps_ab", "eps_bc"):
        ellipsoid[key].err = shaped[key].err = 0.03
    for key in ("a", "b", "c", "eps_ac", "T", "eps_ac_err", "T_err"):
        assert ellipsoid[key] == shaped[key]
    points = np.random.default_rng(42).normal(size=(3, 50))
    assert Ellipsoid_S.estimate_parameters(points) == {
        **Ellipsoid.estimate_parameters(points),
        "sa": 1.0,
        "sb": 1.0,
        "sc": 1.0,
    }
    assert ellipsoid_module.eps_ac_s is not ellipsoid_s_module.eps_ac_s

    shared = ("eps_ab", "eps_bc", "eps_ac", "T", "b", "c", "a", "eps_ac_err", "T_err")
    for plugin in (Ellipsoid, Ellipsoid_S):
        assert tuple(plugin.derived_param_funcs()) == (*shared, "eps_ac_s")
    for key in shared:
        assert Ellipsoid.derived_param_funcs()[key] is Ellipsoid_S.derived_param_funcs()[key]


@pytest.mark.parametrize("plugin", [Ellipsoid, Ellipsoid_S])
def test_constraints_supply_axis_values_without_adding_free_dimensions(plugin):
    params = plugin.default_parameters()
    params.fix_parameters(eps_ab=0.4)
    params.add_equal_constraints(eps_bc=lambda p: 0.5 * p["eps_ab"])
    assert "eps_ab" not in params
    assert "eps_bc" not in params
    assert params["b"] == pytest.approx(1.8)
    assert params["c"] == pytest.approx(1.44)
    assert params["eps_ac"] == pytest.approx(0.52)
    assert params["T"] == pytest.approx((9 - 1.8**2) / (9 - 1.44**2))


@pytest.mark.parametrize("power", [0.2, 0.5, 0.75, 1.0, 1.2])
def test_shaped_jacobian_at_coordinate_planes(power):
    axes = np.array([2.0, 1.5, 1.0])
    points = np.diag(axes)
    geom = Ellipsoid_S(a=2.0, eps_ab=0.25, eps_bc=1 / 3, sa=power, sb=power, sc=power)
    expected_space = np.full((3, 3), 0.0 if power > 0.5 else np.nan)
    np.fill_diagonal(expected_space, 2 * power / axes)
    for derivatives in (geom.jacobian(points), geom.quick_jacobian(*axes, power, power, power, points)):
        np.testing.assert_allclose(derivatives[:3], -np.diag(2 * power / axes), atol=1e-14)
        np.testing.assert_allclose(derivatives[3:6], np.zeros((3, 3)), atol=1e-14)
        np.testing.assert_allclose(derivatives[6:], expected_space, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("geometry", [Ellipsoid, Ellipsoid_S])
def test_axis_jacobian_maps_to_fitted_ellipticities(geometry):
    points = np.array([[1.2, 0.7, -0.4], [-0.2, 0.1, 0.3]])
    powers = {"sa": 1.2, "sb": 0.85, "sc": 1.1} if geometry is Ellipsoid_S else {}
    a, e, f = 3.0, 0.3, 0.4

    def model(a, e, f):
        return geometry(a=a, eps_ab=e, eps_bc=f, **powers)

    da, db, dc = model(a, e, f).jacobian(points)[:3]
    combined = db + (1 - f) * dc
    mapped = (da + (1 - e) * combined, -a * combined, -a * (1 - e) * dc)
    values = np.array([a, e, f])
    for offset, derivative in zip(1e-5 * np.eye(3), mapped, strict=True):
        numeric = (model(*(values + offset))(points) - model(*(values - offset))(points)) / 2e-5
        np.testing.assert_allclose(derivative, numeric, atol=1e-9, rtol=1e-8)
