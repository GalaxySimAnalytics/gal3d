"""Shared Gal3D data, rendering and thread fixtures."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from gal3d import config


@pytest.fixture
def out_dir(pytestconfig) -> Iterator[Path]:
    """Provide a plot output directory and release only figures created by this test."""
    import matplotlib.pyplot as plt

    path = pytestconfig.rootpath / "out" / "tests"
    path.mkdir(parents=True, exist_ok=True)
    existing = set(plt.get_fignums())
    yield path
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


@pytest.fixture(autouse=True)
def force_single_thread():
    old_threads = config.general.number_of_threads
    config.general.number_of_threads = 1
    yield
    config.general.number_of_threads = old_threads


@pytest.fixture
def tng_galaxy_data():
    """Load TNG50 galaxy data for testing."""
    path = Path(__file__).parent / "test_data" / "TNG50_ID46_star_particles_float32.npy"
    try:
        data = np.load(path)
    except FileNotFoundError:
        pytest.fail(f"Missing TNG50 particle sample. Restore the tracked file {path} to run this test.", pytrace=False)
    return data[:, :3], data[:, 3]


@pytest.fixture
def random_galaxy_data(num_particles=10000, axis_ratios=(1.0, 0.5, 0.25)):
    """Reproduce the original NumPy sample without reseeding the process."""
    rng = np.random.RandomState(42)
    positions = rng.randn(num_particles, 3) * 15.0
    masses = rng.rand(num_particles) * 1e10
    positions[:, 1] *= axis_ratios[1]
    positions[:, 2] *= axis_ratios[2]
    return positions, masses


@pytest.fixture
def small_random_galaxy_data(random_galaxy_data):
    """Generate a smaller random galaxy dataset for faster tests."""
    pos, mass = random_galaxy_data
    return pos[:1000], mass[:1000]
