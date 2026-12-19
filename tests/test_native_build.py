"""The installed distribution must expose every native module in the source tree."""

from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.resources import files
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
NATIVE_MODULES = sorted(".".join(p.relative_to(SRC).with_suffix("").parts) for p in (SRC / "gal3d").rglob("*.pyx"))


def test_package_exposes_type_information():
    package = files("gal3d")
    assert (package / "py.typed").is_file()
    for stub in (SRC / "gal3d").rglob("*.pyi"):
        assert (package / stub.relative_to(SRC / "gal3d").as_posix()).is_file(), stub


@pytest.mark.parametrize("module", NATIVE_MODULES)
def test_native_module_installed(module):
    path = import_module(module).__file__
    assert any(path.endswith(suffix) for suffix in EXTENSION_SUFFIXES), path


@pytest.mark.parametrize("double", [False, True])
def test_renderer_reads_current_thread_count_and_honors_overrides(monkeypatch, double):
    from gal3d import config
    from gal3d.visualization.render_wrapper import get_kernel, get_render_image

    monkeypatch.setattr(config.sph_render, "render_double", double)
    args = (-1, 1, -1, 1, 4, 4, get_kernel(), 1, 1)
    monkeypatch.setattr(config.general, "number_of_threads", 0)
    with pytest.raises(ValueError, match="thread count"):
        get_render_image(*args)
    assert get_render_image(*args, numthreads=1).get_image().value.shape == (4, 4)
    monkeypatch.setattr(config.general, "number_of_threads", 2)
    with pytest.raises(ValueError, match="thread count"):
        get_render_image(*args, numthreads=-1)
    assert get_render_image(*args).get_image().value.shape == (4, 4)


def test_shape_import_is_independent_of_particle_and_field_packages():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from gal3d.shape import Structure3D; "
            "assert not {'gal3d.point', 'gal3d.field', 'gal3d.density'}.intersection(sys.modules)",
        ],
        check=True,
    )


def test_fibonacci_sampler_legacy_imports_and_unit_vectors():
    import numpy as np

    from gal3d.field.spherical_field import spherical_vector, util, util_cy
    from gal3d.shape import fibonacci_sampling

    for module in (spherical_vector, util, util_cy):
        assert module.fibonacci_sampling is fibonacci_sampling
    pos, sph = fibonacci_sampling(Num_sampling=67)
    assert pos.shape == sph.shape == (67, 3)
    np.testing.assert_allclose(np.linalg.norm(pos, axis=1), 1.0)
    # Fused operations can leave a small absolute residual at the equator.
    expected_z = (2.0 * np.arange(1, 68) - 1.0) / 67 - 1.0
    np.testing.assert_allclose(pos[:, 2], expected_z, rtol=0, atol=2 * np.finfo(float).eps)
