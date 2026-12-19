"""Contracts shared by the discrete and continuous ellipsoid workflows."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gal3d.density import DensitySource
from gal3d.model_workflow.fit_workflow_plugins import IterateEllipsoidDensity, IterateEllipsoidParticles
from gal3d.model_workflow.fit_workflow_plugins.iterate_ellipsoid_continuous import (
    EllipsoidIterationConfig,
    ShellTensorConfig,
)
from gal3d.point import Particles


class UniformDensity(DensitySource):
    def _evaluate_density(self, pos):
        return np.full(len(pos), 7.0)


@pytest.mark.parametrize("workflow", [IterateEllipsoidDensity, IterateEllipsoidParticles])
@pytest.mark.parametrize("preserve_volume", [False, True])
def test_warm_start_resets_radius_and_preserves_orientation(workflow, preserve_volume):
    fit = workflow()
    angles = [0.35, -0.25, 0.15]
    seed = {"a": 100, "eps_ab": 0.4, "eps_bc": 0.5, "ang1": angles[0], "ang2": angles[1], "ang3": angles[2]}
    axes, rotation = fit._init_trial_ellipsoid(2.0, seed, preserve_volume)
    expected = np.array([2.0, 1.2, 0.6])
    if preserve_volume:
        expected *= 2.0 / np.cbrt(expected.prod())
    np.testing.assert_allclose(axes, expected)
    np.testing.assert_allclose(rotation, Rotation.from_euler("zyx", angles).as_matrix())
    assert seed["a"] == 100

    axes, rotation = fit._init_trial_ellipsoid(3.0, None, preserve_volume)
    np.testing.assert_allclose(axes, [3, 3, 3])
    np.testing.assert_allclose(rotation, np.eye(3))


def test_continuous_defaults_and_keyword_coercion():
    fit = IterateEllipsoidDensity()
    assert fit._parse_iteration_config({}) == EllipsoidIterationConfig()
    assert fit._parse_tensor_config({}) == ShellTensorConfig()
    assert fit._parse_iteration_config({"max_iterations": "2", "tol": "0.02", "volume_conserve": 1}) == (
        EllipsoidIterationConfig(max_iterations=2, tol=0.02, volume_conserve=True)
    )
    cfg = fit._parse_tensor_config({"n_sample": "128", "sigma_clip": None, "log": False, "log_dynamic_range": "2"})
    assert cfg.n_sample == 128
    assert cfg.weight.sigma_clip is None
    assert cfg.weight.log is False
    assert cfg.weight.log_dynamic_range == 2.0


@pytest.mark.parametrize("preserve_volume", [False, True])
def test_shell_results_keep_method_specific_density_and_errors(preserve_volume):
    # A triaxial warm start is self-consistent for both these inputs.
    seed = {"eps_ab": 0.4, "eps_bc": 0.5}
    options = {"init_parameters": seed, "volume_conserve": preserve_volume}
    continuous = UniformDensity().shape_at(2.0, method="gauss_legendre", **options)

    pos = np.diag([1.0, 0.6, 0.3])
    particles = Particles(np.vstack([pos, -pos]), np.ones(6), recenter=False)
    discrete = particles.shape_at(2.0, workflow=IterateEllipsoidParticles, is_enclosed=True, min_particles=6, **options)

    major = 2.0 / np.cbrt(0.18) if preserve_volume else 2.0
    for result in (continuous, discrete):
        np.testing.assert_allclose(result["a"], [major])
        np.testing.assert_allclose(result["eps_ab"], [0.4])
        np.testing.assert_allclose(result["eps_bc"], [0.5])
        np.testing.assert_allclose(result["eps_ab_err"], [0], atol=1e-12)
        np.testing.assert_allclose(result.cost, [0], atol=1e-12)
        np.testing.assert_array_equal(result.n_iterations, [1])
    np.testing.assert_allclose(continuous["parameter"], [7.0])
    np.testing.assert_allclose(discrete["parameter"], [6 / (4 * np.pi / 3 * major**3 * 0.18)])


def test_returned_structure_cannot_change_future_fits(monkeypatch):
    fit = IterateEllipsoidDensity()
    first = UniformDensity().shape_at(2.0, workflow=fit, method="gauss_legendre")
    initial_limit = first["a_lb"][0]
    monkeypatch.setattr(first.structure.parameters.get_parameter("a"), "lb", 99.0)
    second = UniformDensity().shape_at(3.0, workflow=fit, method="gauss_legendre")
    assert second["a_lb"][0] == initial_limit
    assert second.structure.parameters["a"].lb == initial_limit
