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
