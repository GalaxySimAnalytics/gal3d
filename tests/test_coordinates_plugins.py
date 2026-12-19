import importlib

import numpy as np
import pytest

from gal3d.shape import coordinate_plugins
from gal3d.shape.coordinate_plugins import EulerShift, RotateOnly, ShiftEuler, ShiftOnly
from gal3d.shape.coordinate_plugins._rotation_eular_util import EulerAngles


class TestCoordinatePluginPackage:
    def test_package_exports_coordinate_plugins(self):
        assert coordinate_plugins.__all__ == ["EulerShift", "ShiftEuler", "ShiftOnly", "RotateOnly"]
        assert coordinate_plugins.EulerShift is EulerShift
        assert coordinate_plugins.RotateOnly is RotateOnly
        reloaded = importlib.reload(coordinate_plugins)
        assert reloaded.ShiftOnly is ShiftOnly


class TestEulerAngles:
    def test_derivative_matrices_and_jacobian_shapes(self):
        rotation = EulerAngles.from_euler("zyx", [0.1, 0.2, 0.3])
        matrices = rotation.d_euler("zyx")
        assert len(matrices) == 3
        assert all(matrix.shape == (3, 3) for matrix in matrices)

        jacobian = rotation.jacobian_euler(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), seq="zyx")
        assert len(jacobian) == 3
        assert all(term.shape == (2, 3) for term in jacobian)


class TestShiftOnly:
    def test_shift_roundtrip_quick_methods_jacobian_and_metadata(self):
        pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        coord = ShiftOnly(x=0.5, y=-1.0, z=2.0)
        transformed = coord(pos)
        np.testing.assert_allclose(coord.inverse(transformed), pos)
        np.testing.assert_allclose(ShiftOnly.quick_call(0.5, -1.0, 2.0, pos), transformed)
        np.testing.assert_allclose(ShiftOnly.quick_inverse(0.5, -1.0, 2.0, transformed), pos)

        jacobian = coord.jacobian(pos)
        quick_jacobian = ShiftOnly.quick_jacobian(0.5, -1.0, 2.0, pos)
        assert len(jacobian) == 3
        assert jacobian[0].tolist() == [[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        np.testing.assert_allclose(quick_jacobian, jacobian)
        assert ShiftOnly.default_parameters()["x"] == 0.0
        assert ShiftOnly.estimate_parameters(pos) == {"x": 2.5, "y": 3.5, "z": 4.5}
        assert ShiftOnly.PNlatex()["x"] == "x_c"
        assert "mathbf" in coord._latex_equation
        assert "begin" in coord._latex_other


class TestRotateOnly:
    def test_rotation_roundtrip_quick_methods_estimation_and_latex(self):
        pos = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        coord = RotateOnly(ang1=0.2, ang2=-0.1, ang3=0.3)
        transformed = coord(pos)
        np.testing.assert_allclose(coord.inverse(transformed), pos, atol=1e-12)
        np.testing.assert_allclose(RotateOnly.quick_call(0.2, -0.1, 0.3, pos), transformed)
        np.testing.assert_allclose(RotateOnly.quick_inverse(0.2, -0.1, 0.3, transformed), pos, atol=1e-12)

        jacobian = coord.jacobian(pos)
        quick_jacobian = RotateOnly.quick_jacobian(0.2, -0.1, 0.3, pos)
        assert len(jacobian) == 3
        assert all(term.shape == (2, 3) for term in jacobian)
        np.testing.assert_allclose(quick_jacobian, jacobian)
        assert RotateOnly.default_parameters()["ang1"] == 0.0
        assert set(RotateOnly.estimate_parameters(np.eye(3))) == {"ang1", "ang2", "ang3"}
        np.testing.assert_allclose(RotateOnly.mat_to_angle(np.eye(3)), np.zeros(3), atol=1e-12)
        assert RotateOnly.PNlatex()["ang1"] == r"\alpha"
        assert "R_{zyx}" in coord._latex_equation
        assert "R_{z}" in coord._latex_other

    def test_estimate_fallback_and_derived_rotation_values(self, monkeypatch):
        monkeypatch.setattr(
            EulerAngles, "from_matrix", classmethod(lambda cls, matrix: (_ for _ in ()).throw(ValueError("bad matrix")))
        )
        assert RotateOnly.estimate_parameters(np.eye(3)) == {"ang1": 0.0, "ang2": 0.0, "ang3": 0.0}

        coord = RotateOnly(ang1=0.2, ang2=-0.1, ang3=0.3)
        coord.parameters["ang1"].err = 0.01
        coord.parameters["ang2"].err = 0.02
        coord.parameters["ang3"].err = 0.03
        assert coord.parameters["angle"].tolist() == [0.2, -0.1, 0.3]
        assert coord.parameters["rot_matrix"].shape == (3, 3)
        assert 0.0 <= coord.parameters["x_axis_angle"] <= np.pi / 2
        assert 0.0 <= coord.parameters["z_axis_angle"] <= np.pi / 2
        assert coord.parameters["x_axis_angle_err"] >= 0.0
        assert coord.parameters["z_axis_angle_err"] >= 0.0


class TestEulerShiftAndShiftEuler:
    def test_euler_shift_roundtrip_quick_methods_estimation_and_metadata(self):
        pos = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        coord = EulerShift(x=0.5, y=-0.25, z=0.75, ang1=0.1, ang2=0.2, ang3=-0.1)
        transformed = coord(pos)
        np.testing.assert_allclose(coord.inverse(transformed), pos, atol=1e-12)
        np.testing.assert_allclose(EulerShift.quick_call(0.5, -0.25, 0.75, 0.1, 0.2, -0.1, pos), transformed)
        np.testing.assert_allclose(
            EulerShift.quick_inverse(0.5, -0.25, 0.75, 0.1, 0.2, -0.1, transformed), pos, atol=1e-12
        )

        jacobian = coord.jacobian(pos)
        quick_jacobian = EulerShift.quick_jacobian(0.5, -0.25, 0.75, 0.1, 0.2, -0.1, pos)
        assert len(jacobian) == 6
        assert all(term.shape == (3, 3) for term in jacobian)
        np.testing.assert_allclose(quick_jacobian, jacobian)
        assert EulerShift.default_parameters()["ang3"] == 0.0
        assert set(EulerShift.estimate_parameters(pos)) == {"x", "y", "z", "ang1", "ang2", "ang3"}
        np.testing.assert_allclose(EulerShift.mat_to_angle(np.eye(3)), np.zeros(3), atol=1e-12)
        assert EulerShift.PNlatex()["ang2"] == r"\beta"
        assert coord.parameters["pos"].tolist() == [0.5, -0.25, 0.75]
        assert coord.parameters["angle"].tolist() == [0.1, 0.2, -0.1]
        assert coord.parameters["rot_matrix"].shape == (3, 3)
        assert coord.parameters["x_axis_angle"] >= 0.0
        assert coord.parameters["z_axis_angle"] >= 0.0
        assert "mathbf" in coord._latex_equation
        assert "begin" in coord._latex_other

    def test_euler_shift_estimate_fallback(self, monkeypatch):
        monkeypatch.setattr(
            EulerAngles, "from_matrix", classmethod(lambda cls, matrix: (_ for _ in ()).throw(ValueError("bad matrix")))
        )
        estimated = EulerShift.estimate_parameters([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
        assert estimated == {"x": 2.0, "y": 3.0, "z": 4.0, "ang1": 0.0, "ang2": 0.0, "ang3": 0.0}

    def test_zero_shift_branch_and_shift_euler_roundtrip(self):
        pos = np.array([[1.0, 2.0, 3.0]])
        zero_shift = EulerShift(x=0.0, y=0.0, z=0.0, ang1=0.0, ang2=0.0, ang3=0.0)
        np.testing.assert_allclose(zero_shift(pos), pos)

        zero_shift_euler = ShiftEuler(x=0.0, y=0.0, z=0.0, ang1=0.0, ang2=0.0, ang3=0.0)
        np.testing.assert_allclose(zero_shift_euler(pos), pos)

        coord = ShiftEuler(x=0.5, y=-0.25, z=0.75, ang1=0.1, ang2=0.2, ang3=-0.1)
        transformed = coord(pos)
        np.testing.assert_allclose(coord.inverse(transformed), pos, atol=1e-12)
        assert coord.parameters["angle"].tolist() == [0.1, 0.2, -0.1]
        assert coord.parameters["x_axis_angle_err"] == 0.0
        assert coord.parameters["z_axis_angle_err"] == 0.0
        assert "R_{zyx}" in coord._latex_equation


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift, ShiftEuler])
@pytest.mark.parametrize("ang1, ang3", [(0.3, -0.2), (2.5, -2.1), (np.pi / 2, np.pi / 2)])
def test_folded_axis_angles_and_uncertainties(plugin, ang1, ang3):
    ang2 = 0.4
    params = plugin.default_parameters()
    for name, value, err in zip(("ang1", "ang2", "ang3"), (ang1, ang2, ang3), (0.01, 0.02, 0.03), strict=True):
        params[name] = value
        params[name].err = err

    # For zyx Euler angles, Rxx = cos(ang1) cos(ang2), Rzz = cos(ang3) cos(ang2).
    # Folding at pi/2 makes the central difference zero exactly at the turning point.
    for axis, outer, sigma in (("x", ang1, 0.01), ("z", ang3, 0.03)):
        expected = np.arccos(abs(np.cos(outer) * np.cos(ang2)))
        if outer == np.pi / 2:
            error = 0.0
        else:
            error = np.hypot(sigma * np.sin(outer) * np.cos(ang2), 0.02 * np.cos(outer) * np.sin(ang2)) / np.sin(
                expected
            )
        assert params[f"{axis}_axis_angle"] == pytest.approx(expected)
        assert params[f"{axis}_axis_angle_err"] == pytest.approx(error, abs=1e-9)


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift])
def test_rotation_class_sequence_controls_matrix_conversion(plugin, monkeypatch):
    monkeypatch.setattr(plugin, "EulerSeq", "xyz")
    angles = [0.2, -0.1, 0.3]
    matrix = EulerAngles.from_euler("xyz", angles).as_matrix()
    np.testing.assert_allclose(plugin.mat_to_angle(matrix), angles)


@pytest.mark.parametrize("plugin", [ShiftEuler, EulerShift])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
def test_translation_frame_and_cross_inverse(plugin, scale):
    # A quarter turn maps the world x-axis to the local y-axis.
    center = scale * np.array([0.1, 0.0, 0.0])
    values = (*center, np.pi / 2, 0.0, 0.0)
    coord = plugin(*values)
    points = np.array([center, [2.0, 1.0, 0.5]])
    rotated = points[:, [1, 0, 2]] * [-1, 1, 1]
    expected = rotated - ([0.0, center[0], 0.0] if plugin is ShiftEuler else center)
    normal = coord(points)
    quick = plugin.quick_call(*values, points)
    for actual in (normal, quick):
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(coord.inverse(quick), points, atol=1e-14, rtol=0)
    np.testing.assert_allclose(plugin.quick_inverse(*values, normal), points, atol=1e-14, rtol=0)


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift, ShiftEuler])
def test_sequence_and_mutated_angles_govern_all_rotation_views(plugin):
    angles = [0.3, -0.2, 0.5]
    shift = [] if plugin is RotateOnly else [0.0, 0.0, 0.0]
    coord = plugin(*shift, *angles, seq="xyz")
    for alpha in (0.3, 0.8):
        coord.parameters["ang1"] = angles[0] = alpha
        expected = EulerAngles.from_euler("xyz", angles).as_matrix()
        np.testing.assert_allclose(coord.parameters["rot_matrix"], expected, atol=1e-14)
        np.testing.assert_allclose(coord(np.eye(3)), expected.T, atol=1e-14)
        np.testing.assert_allclose(coord.inverse(expected.T), np.eye(3), atol=1e-14)
        np.testing.assert_allclose(
            plugin.quick_inverse(*shift, *angles, expected.T.copy(), seq="xyz"), np.eye(3), atol=1e-14
        )
        for i, axis in [(0, "x"), (2, "z")]:
            assert coord.parameters[f"{axis}_axis_angle"] == pytest.approx(np.arccos(abs(expected[i, i])))


def test_shift_euler_subtracts_large_world_center_before_rotating():
    center = np.array([1e12, -2e12, 3e12])
    values = (*center, 0.41, -0.32, 0.27)
    offset = np.array([[0.125, 0.25, -0.5]])
    local = ShiftEuler.quick_call(*values, center + offset)
    np.testing.assert_allclose(local, RotateOnly(*values[3:])(offset), rtol=0, atol=1e-14)


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift, ShiftEuler])
def test_class_sequence_applies_to_parameter_sets_and_can_be_overridden(plugin, monkeypatch):
    from gal3d.shape import StructureCore

    monkeypatch.setattr(plugin, "EulerSeq", "xyz")
    shape = StructureCore(plugin, "Ellipsoid")
    angles = [0.41, 0.32, 0.27]
    shape.parameters.set_value(**dict(zip(RotateOnly.PN, angles, strict=True)))
    np.testing.assert_allclose(shape.parameters["rot_matrix"].T, shape.transform_pos(np.eye(3)))
    shift = [] if plugin is RotateOnly else [0.0, 0.0, 0.0]
    coord = plugin(*shift, *angles, seq="zyx")
    np.testing.assert_allclose(coord(np.eye(3)), EulerAngles.from_euler("zyx", angles).as_matrix().T)


def test_custom_rotation_plugin_inherits_derived_values(monkeypatch):
    from gal3d.shape.coordinate import Coordinate

    monkeypatch.setattr(Coordinate, "_plugins", Coordinate.all_plugins())

    class CustomRotation(RotateOnly):
        EulerSeq = "xyz"

    values = (0.3, -0.2, 0.5)
    coord = CustomRotation(*values)
    expected = EulerAngles.from_euler("xyz", values).as_matrix()
    np.testing.assert_allclose(coord(np.eye(3)), expected.T)
    np.testing.assert_allclose(coord.parameters["rot_matrix"], expected)
    np.testing.assert_allclose(coord.jacobian(np.eye(3)), CustomRotation.quick_jacobian(*values, np.eye(3)))


@pytest.mark.parametrize("plugin", [EulerShift, ShiftEuler])
def test_estimate_maps_median_to_origin_in_the_declared_frame(plugin, monkeypatch):
    angles = {"ang1": 0.4, "ang2": -0.2, "ang3": 0.3}
    monkeypatch.setattr(plugin, "_estimate_angles", classmethod(lambda cls, pos: angles))
    center = np.array([0.11, -0.07, 0.08])
    points = center + np.vstack([np.eye(3), -np.eye(3)])
    estimate = plugin(**plugin.estimate_parameters(points))
    np.testing.assert_allclose(estimate(center), np.zeros((1, 3)), atol=1e-14)


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift, ShiftEuler])
def test_instance_jacobian_is_independent_of_legacy_fast_override(plugin, monkeypatch):
    points = np.eye(3)
    values = [0.01] * len(plugin.PN)
    obj = plugin(*values)
    expected = obj.jacobian(points)
    monkeypatch.setattr(plugin, "quick_jacobian", staticmethod(lambda *args: ()))
    np.testing.assert_allclose(obj.jacobian(points), expected)
