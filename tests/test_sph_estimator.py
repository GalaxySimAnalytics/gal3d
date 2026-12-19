"""SPH query, cache and numerical contracts at the Python/native boundary."""

import numpy as np
import pytest

from gal3d.point.density_estimator_plugins import DensityEstimatorSPH, estimator_sph as sph


@pytest.fixture
def particles():
    rng = np.random.default_rng(35)
    return rng.normal(size=(24, 3)), rng.uniform(1.0, 4.0, 24)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cached_particle_values_and_custom_queries(particles, dtype):
    pos, mass = [field.astype(dtype) for field in particles]
    est = DensityEstimatorSPH(pos, mass, k_nearest=5, workers=1)
    for name in ("parameter", "gradient", "hsm"):
        values = getattr(est, name)
        assert values is getattr(est, name)
        assert values.dtype == np.float64
        np.testing.assert_array_equal(values, getattr(est, "get_" + name)(pos))

    targets = pos[:4] + 0.1
    distances, indices = est.tree.query(targets, k=7, p=1)
    native = (distances, indices.astype(np.int32), mass.astype(float))
    lengths = est.hsm.copy()
    options = {"k": 7, "p": 1, "unused": 0}
    np.testing.assert_array_equal(est.get_hsm(targets, **options), distances[:, -1])
    np.testing.assert_array_equal(est.get_parameter(targets, **options), sph.sph_density(*native, lengths))
    np.testing.assert_array_equal(
        est.get_gradient(targets, **options),
        sph.sph_gradient(*native, pos.astype(float), lengths, targets.astype(float)),
    )
    np.testing.assert_array_equal(est.hsm, lengths)
    np.testing.assert_array_equal(est.get_parameter(pos), est.parameter)
    np.testing.assert_array_equal(est.get_parameter(targets[0]), est.get_parameter(targets[:1]))


def test_runtime_mass_changes_and_read_only_inputs(particles):
    pos, mass = particles
    est = DensityEstimatorSPH(pos, mass, k_nearest=5, workers=1)
    first = est.get_parameter(pos)
    mass *= 2
    mass.flags.writeable = False
    pos.flags.writeable = False
    np.testing.assert_allclose(est.get_parameter(pos), first * 2)
    np.testing.assert_array_equal(est.get_gradient(pos), est.gradient)
    assert not np.shares_memory(est.pos, pos)
    assert est.mass is mass


def test_constructor_and_query_option_precedence(particles):
    est = DensityEstimatorSPH(*particles, k_nearest=3, k=5, r_cut=2, distance_upper_bound=5, leafsize=11, workers=1)
    assert est.tree.leafsize == 11
    target = [[0.0, 0.0, 0.0]]
    expected, _ = est.tree.query(target, k=5, distance_upper_bound=5.0)
    np.testing.assert_array_equal(est.get_hsm(target), expected[:, -1])
    assert np.isinf(est.get_hsm(target, distance_upper_bound=0.001)[0])
    np.testing.assert_array_equal(est.get_hsm(target), expected[:, -1])


def test_hsm_does_not_retain_the_neighbor_matrix(particles):
    est = DensityEstimatorSPH(*particles, k_nearest=7, workers=1)
    assert est.hsm.flags.owndata
    assert est.hsm.flags.c_contiguous


def test_gradient_accepts_fortran_and_transposed_positions(particles):
    pos, mass = particles
    targets = pos[:6] + 0.2
    reference = DensityEstimatorSPH(pos, mass, k_nearest=7, workers=1)
    alternate = DensityEstimatorSPH(np.asfortranarray(pos), mass, k_nearest=7, workers=1)
    np.testing.assert_array_equal(alternate.gradient, reference.gradient)
    np.testing.assert_array_equal(alternate.get_gradient(targets.T.copy()), reference.get_gradient(targets))
