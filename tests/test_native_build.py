"""The installed distribution must expose every native module in the source tree."""

from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
NATIVE_MODULES = sorted(".".join(p.relative_to(SRC).with_suffix("").parts) for p in (SRC / "gal3d").rglob("*.pyx"))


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
