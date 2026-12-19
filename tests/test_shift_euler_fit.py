"""Verify ShiftEuler against surfaces constructed directly in world coordinates."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gal3d.shape import Structure3D


@pytest.fixture(params=["Ellipsoid", "Ellipsoid_S"])
def shifted_surface(request):
    center = np.array([0.11, -0.07, 0.08])
    angles = (0.41, -0.32, 0.27)
    powers = np.array([1.25, 0.85, 1.1]) if request.param == "Ellipsoid_S" else np.ones(3)
    directions = np.random.default_rng(758).normal(size=(96, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # Sum of |local_i / axis_i| ** (2 * power_i) equals one.
    local = [3.0, 2.25, 1.35] * np.sign(directions) * np.abs(directions) ** (1 / powers)
    points = Rotation.from_euler("zyx", angles).inv().apply(local) + center

    shape = Structure3D("ShiftEuler", request.param, "sums_dev", "isodensity_curve_fcall")
    shape.parameters.set_value(
        x=center[0],
        y=center[1],
        z=center[2],
        ang1=angles[0],
        ang2=angles[1],
        ang3=angles[2],
        a=3.0,
        eps_ab=0.25,
        eps_bc=0.4,
    )
    if request.param == "Ellipsoid_S":
        shape.parameters.set_value(sa=powers[0], sb=powers[1], sc=powers[2])
    return shape, points, center


def test_shift_euler_surface(shifted_surface):
    shape, points, center = shifted_surface
    np.testing.assert_allclose(shape(points), 1.0, atol=1e-12, rtol=0)
    values, radii = shape.quick_call(pos=points)
    np.testing.assert_allclose(values, 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(radii, np.linalg.norm(points - center, axis=1), atol=1e-12, rtol=0)


def test_shift_euler_diameter_intersections(shifted_surface):
    shape, points, center = shifted_surface
    offsets = points[:6] - center
    start, end = center - 2 * offsets, center + 2 * offsets
    expected = np.linalg.norm(offsets, axis=1)[:, None] * [1, 3]
    np.testing.assert_allclose(shape.line_intersect(start, end), expected, rtol=1e-7)
    np.testing.assert_allclose(shape.quick_line_intersect(pos1=start, pos2=end), expected, rtol=1e-7)


def test_shift_euler_fit_recovers_world_center(shifted_surface):
    shape, points, center = shifted_surface
    shape.parameters.set_value(x=0.0, y=0.0, z=0.0, ang1=0.34)
    result = shape.fit(points, estimate=False)
    fitted = result[0]
    np.testing.assert_allclose(fitted.parameters["pos"], center, atol=1e-6)
    np.testing.assert_allclose(fitted(points), 1.0, atol=1e-6)
    np.testing.assert_allclose(fitted.quick_call(pos=points)[0], 1.0, atol=1e-6)


def test_world_center_within_bounds_even_when_rotated_component_exceeds_them():
    center = np.array([0.16, 0.16, 0.02])
    angles = (np.pi / 4, 0.0, 0.0)
    rotation = Rotation.from_euler("zyx", angles)
    assert rotation.apply(center)[1] > 0.2
    directions = np.random.default_rng(722).normal(size=(96, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = rotation.inv().apply(directions * [3.0, 2.1, 1.26]) + center
    shape = Structure3D("ShiftEuler", "Ellipsoid", "sums_dev_rscale", "isodensity_curve_dcall")
    shape.parameters.fix_parameters(ang1=angles[0], ang2=0.0, ang3=0.0, a=3.0, eps_ab=0.3, eps_bc=0.4)
    fitted = shape.fit(points, estimate=False)[0]
    np.testing.assert_allclose(fitted.parameters["pos"], center, atol=1e-6, rtol=0)
    np.testing.assert_allclose(fitted.f_ray_d(points), 1.0, atol=1e-6, rtol=0)


def test_initial_angles_preserve_principal_axes_when_svd_returns_a_reflection(monkeypatch):
    from gal3d.shape.coordinate_plugins import ShiftEuler

    # Singular vector signs vary across LAPACK builds. Force a left-handed basis.
    center = np.array([0.12, -0.07, 0.06])
    rotation = Rotation.from_euler("zyx", [0.67, -0.39, 0.28])
    axes = np.diag([3.0, 2.1, 1.26])
    points = rotation.inv().apply(np.vstack([axes, -axes])) + center
    svd = np.linalg.svd

    def reflected_svd(*args, **kwargs):
        u, values, basis = svd(*args, **kwargs)
        if np.linalg.det(basis) > 0:
            u[:, -1] *= -1
            basis[-1] *= -1
        return u, values, basis

    monkeypatch.setattr(np.linalg, "svd", reflected_svd)
    estimate = ShiftEuler(**ShiftEuler.estimate_parameters(points))
    np.testing.assert_allclose(np.abs(estimate(points)), np.vstack([axes, axes]), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.det(estimate["rot_matrix"]), 1.0, atol=1e-12, rtol=0)


@pytest.mark.parametrize("seed", [37, 38])
def test_default_fit_with_nonzero_center_and_estimated_angles(seed):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(96, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    angles = rng.uniform([-np.pi, -1.57, -np.pi], [np.pi, 1.57, np.pi])
    offsets = Rotation.from_euler("zyx", angles).inv().apply(directions * [3.0, 2.1, 1.26])
    center = np.array([0.12, -0.07, 0.06])
    points = np.vstack([offsets, -offsets]) + center
    model = Structure3D("ShiftEuler", "Ellipsoid", "sums_dev", "isodensity_curve_fcall")
    fitted = model.fit(points)[0]
    np.testing.assert_allclose(fitted.parameters["pos"], center, rtol=0, atol=1e-6)
    np.testing.assert_allclose(fitted(points), 1.0, rtol=0, atol=1e-6)
