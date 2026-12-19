"""Numerical projection contracts shared by particle, field and native renderers."""

import subprocess
import sys

import numpy as np
import pytest

from gal3d import config
from gal3d.density import DensitySource
from gal3d.visualization.hist2d import hist_2d, render_2d
from gal3d.visualization.model_projector import ImageData
from gal3d.visualization.render_wrapper import get_kernel, get_render_image
from gal3d.visualization.show import ImageData as DisplayImage


def test_uniform_density_grid_and_display_alias():
    class Uniform(DensitySource):
        def _evaluate_density(self, pos):
            return np.full(len(pos), 2.0)

    image = Uniform().project_2d_los(x_range=(-1, 3), y_range=(1, 9), z_range=(-1, 2), resolution=4)
    assert isinstance(image, ImageData)
    assert ImageData is DisplayImage
    np.testing.assert_array_equal(image.xs, [-0.5, 0.5, 1.5, 2.5])
    np.testing.assert_array_equal(image.ys, [2, 4, 6, 8])
    np.testing.assert_allclose(image.value, 6)
    assert image.extent == (-1, 3, 1, 9)
    assert image.total_quantity == pytest.approx(192)


@pytest.mark.parametrize("double", [False, True])
def test_rectangular_native_image_and_histogram(double, monkeypatch):
    monkeypatch.setattr(config.sph_render, "render_double", double)
    renderer = get_render_image(-1, 3, 1, 10, 4, 3, get_kernel(), 1, 1)
    image = renderer.get_image()
    reference = hist_2d(np.array([1]), np.array([2]), x_range=(-1, 3), y_range=(1, 10), gridsize=(4, 3), density=False)
    assert isinstance(image, ImageData)
    assert image.value.dtype == (np.float64 if double else np.float32)
    assert image.value.shape == reference.value.shape == (3, 4)
    np.testing.assert_array_equal(image.xs, reference.xs)
    np.testing.assert_array_equal(image.ys, reference.ys)
    assert image.pixel_area == reference.pixel_area == 3


@pytest.mark.parametrize(("double", "hsm"), [(True, np.nan), (False, 1e40)])
def test_render_requires_finite_lengths_in_output_precision(monkeypatch, double, hsm):
    monkeypatch.setattr(config.sph_render, "render_double", double)

    def unexpected_renderer(*args):
        pytest.fail("Invalid smoothing lengths reached the native renderer")

    monkeypatch.setattr("gal3d.visualization.hist2d.get_render_image", unexpected_renderer)
    with pytest.raises(ValueError, match="finite smoothing lengths"):
        render_2d(np.zeros((1, 3)), np.ones(1), np.array([hsm]))


def test_numerical_projection_imports_without_plotting():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from gal3d.visualization import hist2d, los_integr, ModelProjector; "
            "assert 'matplotlib.pyplot' not in sys.modules",
        ],
        check=True,
    )


def test_rectangular_histogram_density_conserves_weight():
    image = hist_2d(
        np.array([0.5, 2.5]),
        np.array([1.5, 7.5]),
        weights=np.array([2.0, 4.0]),
        gridsize=(4, 3),
        x_range=(0, 4),
        y_range=(0, 9),
    )
    assert image.value.shape == (3, 4)
    assert image.value[0, 0] == pytest.approx(2 / 3)
    assert image.value[2, 2] == pytest.approx(4 / 3)
    assert image.total_quantity == pytest.approx(6)
