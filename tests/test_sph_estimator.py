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


@pytest.mark.parametrize("method", ["get_gradient", "get_parameter"])
def test_native_dispatch_rejects_incomplete_neighbors(particles, monkeypatch, method):
    def unexpected_kernel(*args):
        pytest.fail("Incomplete neighbor data reached the native kernel")

    monkeypatch.setattr(sph, "sph_density", unexpected_kernel)
    monkeypatch.setattr(sph, "sph_gradient", unexpected_kernel)
    pos, mass = particles
    est = DensityEstimatorSPH(pos, mass, k_nearest=5, workers=1)
    query = getattr(est, method)
    target = [[0.0, 0.0, 0.0]]
    missing = len(pos) + 1
    assert np.isinf(est.get_hsm(target, k=missing)[0])
    assert np.isfinite(est.get_hsm(target, k=[missing, 2])[0])
    for options in ({"k": missing}, {"k": [missing, 2]}, {"distance_upper_bound": 0.001}):
        with pytest.raises(ValueError, match="missing neighbors"):
            query(target, **options)

    short_mass = DensityEstimatorSPH(pos, mass[:2], k_nearest=5, workers=1)
    with pytest.raises(ValueError, match="mass"):
        getattr(short_mass, method)(target)


def test_small_particle_sets_can_still_query_lengths_and_override_k(particles):
    pos, mass = particles
    est = DensityEstimatorSPH(pos, mass, k_nearest=32, workers=1)
    assert np.isinf(est.hsm).all()
    assert np.isfinite(est.get_parameter(pos, k=5)).all()
    assert np.isfinite(est.get_gradient(pos, k=[3, 5])).all()


@pytest.mark.parametrize("method", ["get_parameter", "get_gradient"])
def test_native_dispatch_requires_neighbor_matrix_and_supports_empty_targets(particles, method):
    est = DensityEstimatorSPH(*particles, k_nearest=5, workers=1)
    query = getattr(est, method)
    with pytest.raises(ValueError, match="neighbor matrix"):
        query([[0, 0, 0]], k=1)
    with pytest.raises(ValueError, match="positive"):
        query([[0, 0, 0]], k=[0, 1])
    assert query([]).shape == ((0,) if method == "get_parameter" else (0, 3))


def test_single_neighbor_lengths_preserve_target_axis(particles):
    est = DensityEstimatorSPH(*particles, k_nearest=1, workers=1)
    target = [0.5, -0.2, 0.7]
    expected, _ = est.tree.query([target], k=1)
    np.testing.assert_array_equal(est.get_hsm(target), expected)
    np.testing.assert_array_equal(est.hsm, np.zeros(len(particles[0])))
    assert np.isinf(est.get_hsm(target, distance_upper_bound=0.001)[0])
