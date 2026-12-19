"""Scientific fixture isolation and missing-data diagnostics."""

import numpy as np
import pytest


def test_generated_particles_leave_global_rng_unchanged(request):
    get_state = np.random.get_state
    before = get_state()
    pos, mass = request.getfixturevalue("random_galaxy_data")
    np.testing.assert_equal(get_state(), before)
    # Preserve the dataset used by the original particle regression tests.
    np.testing.assert_allclose(pos[0], [7.45071229516849, -1.0369822587838848, 2.428832017877597])
    assert mass.shape == (10_000,)
    assert mass[0] == pytest.approx(8318686148.238282)


def test_missing_tng_data_fails_the_request(request, monkeypatch):
    def missing(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(np, "load", missing)
    with pytest.raises(pytest.fail.Exception, match="TNG50_ID46_star_particles_float32.npy"):
        request.getfixturevalue("tng_galaxy_data")
