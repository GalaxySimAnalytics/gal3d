"""Independent analytic and numerical checks of the Euler coordinate Jacobians."""

from itertools import product

import numpy as np
import pytest

from gal3d.shape.coordinate_plugins import EulerShift, RotateOnly, ShiftEuler
from gal3d.shape.coordinate_plugins.euler_shift import EulerAngles


def _rodrigues_derivative(seq, angles, index):
    """Differentiate one factor of the rotation product at the supplied angles."""
    identity = np.eye(3)
    result = identity
    # Extrinsic rotations act in input order, intrinsic rotations in reverse.
    order = range(3) if seq.islower() else reversed(range(3))
    for i in order:
        axis = identity["xyz".index(seq[i].lower())]
        generator = np.cross(axis, identity).T
        angle = angles[i]
        rotation = identity + np.sin(angle) * generator + (1 - np.cos(angle)) * (generator @ generator)
        if i == index:
            rotation = generator @ rotation
        result = rotation @ result
    return result


_SEQUENCES = ["".join(s) for s in product("xyz", repeat=3) if s[0] != s[1] and s[1] != s[2]]


@pytest.mark.parametrize("seq", _SEQUENCES + [s.upper() for s in _SEQUENCES])
def test_derivative_matrices_follow_axis_order(seq):
    angles = (0.41, 0.32, -0.27)
    rotation = EulerAngles.from_euler(seq, angles)
    derivatives = rotation.d_euler(seq)
    assert len(derivatives) == 3
    for i, derivative in enumerate(derivatives):
        expected = _rodrigues_derivative(seq, angles, i)
        np.testing.assert_allclose(derivative, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("plugin", [RotateOnly, EulerShift, ShiftEuler])
@pytest.mark.parametrize("quick", [False, True], ids=["instance", "quick"])
@pytest.mark.parametrize(
    ("seq", "middle"),
    [
        (None, -0.32),
        (None, np.pi / 2),
        ("xyz", 2.3),  # Outside the principal range returned by as_euler.
        ("XZY", -np.pi / 2),
        ("zxz", 0.0),  # Singular repeated-axis rotation.
        ("YXY", -0.54),
    ],
)
def test_coordinate_jacobian_matches_each_parameter(plugin, quick, seq, middle):
    pos = np.array([[1.3, -0.7, 2.1], [-0.2, 0.4, 0.6]])
    angles = [0.41, middle, 0.27]
    values = np.array(angles if plugin is RotateOnly else [0.11, -0.07, 0.08, *angles])
    options = {} if seq is None else {"seq": seq}

    def transform(params):
        if quick:
            return plugin.quick_call(*params, pos=pos, **options)
        return plugin(*params, **options)(pos)

    if quick:
        derivatives = plugin.quick_jacobian(*values, pos=pos, **options)
    else:
        derivatives = plugin(*values, **options).jacobian(pos)

    # Differentiate the forward map in its input coordinates even at gimbal lock.
    step = 1e-6
    for name, derivative, delta in zip(plugin.PN, derivatives, step * np.eye(len(values)), strict=True):
        expected = (transform(values + delta) - transform(values - delta)) / (2 * step)
        np.testing.assert_allclose(derivative, expected, rtol=0, atol=2e-9, err_msg=name)


def test_degree_input_uses_degree_derivatives_and_preserves_original_angles():
    degrees = np.array([23.0, 90.0, 20.0])
    rotation = EulerAngles.from_euler("zyx", degrees, degrees=True)
    radians = np.deg2rad(degrees)
    degrees[:] = 0
    for i, derivative in enumerate(rotation.d_euler("zyx")):
        expected = _rodrigues_derivative("zyx", radians, i) * np.pi / 180
        np.testing.assert_allclose(derivative, expected, rtol=0, atol=1e-14)


def test_matrix_input_uses_principal_angles_in_requested_sequence():
    angles = (0.3, -0.2, 0.1)
    matrix = EulerAngles.from_euler("xyz", angles).as_matrix()
    derivatives = EulerAngles.from_matrix(matrix).d_euler("xyz")
    for i, derivative in enumerate(derivatives):
        np.testing.assert_allclose(derivative, _rodrigues_derivative("xyz", angles, i), rtol=0, atol=1e-14)
