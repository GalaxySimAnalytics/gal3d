"""Behavior of the projection cache independent of numerical rendering backends."""

import numpy as np
import pytest

from gal3d.visualization.model_projector import ImageData, ModelProjector, ModelProjectorBase

XR = (-1, 1)
YR = (-2, 2)
ZR = (-20, 20)


@pytest.fixture
def projector(monkeypatch):
    monkeypatch.setattr(ModelProjector, "_plugins", {})

    class Projector(ModelProjectorBase):
        def _image(self, x_range, y_range, nbins, z_range, rotation, **kwargs):
            value = np.full((nbins, nbins), kwargs.get("scale", 1))
            if rotation is not None:
                value = rotation.copy()
            return ImageData(value, np.linspace(*x_range, nbins), np.linspace(*y_range, nbins), x_range, y_range)

        @ModelProjectorBase.ImageCache
        def preview(self, x_range, y_range, nbins=3, z_range=ZR, rotation=None):
            return self._image(x_range, y_range, nbins, z_range, rotation, scale=2)

    return Projector(cache_len=2)


def test_projection_lru_and_isolation(projector):
    first = projector.image(XR, YR, 2, ZR)
    second = projector.image(XR, YR, 3, ZR)
    assert projector.image(XR, YR, 2, ZR) is first
    projector.image(XR, YR, 2, (-1, 1))
    assert projector.image(XR, YR, 3, ZR) is not second
    assert type(projector)().image(XR, YR, 2, ZR) is not first


def test_omitted_defaults_match_explicit_arguments_per_decorated_method(projector):
    full = projector.image(XR, YR)
    assert full.value.shape == (100, 100)
    assert projector.image(y_range=YR, x_range=XR, nbins=100, z_range=ZR) is full

    preview = projector.preview(XR, YR)
    assert projector.preview(XR, YR, 3, ZR) is preview
    assert projector.image(XR, YR, 3, ZR) is not preview


def test_projection_options_do_not_contaminate_cached_defaults(projector):
    plain = projector.image(XR, YR, 2, ZR)
    scaled = projector.image(XR, YR, 2, ZR, scale=4)
    np.testing.assert_array_equal(scaled.value, 4)
    scale = np.array([[0, 1], [2, 3]])
    for _ in range(2):
        image = projector.image(XR, YR, 2, ZR, scale=scale)
        np.testing.assert_array_equal(image.value, scale)
        scale += 1
    assert projector.image(XR, YR, 2, ZR) is plain


def test_cache_does_not_mask_invalid_ranges_or_rotation_shape(projector):
    rotation = np.eye(3)
    projector.image(XR, YR, 3, ZR, rotation)
    with pytest.raises(ValueError, match="Rotation matrix"):
        projector.image(XR, YR, 3, ZR, rotation.ravel())
    with pytest.raises(ValueError, match="Invalid x_range"):
        projector.image((*XR, 4), YR, 3, ZR, rotation)
    with pytest.raises(ValueError, match="Invalid y_range"):
        projector.image(XR, (1,), 3, ZR, rotation)


def test_rotation_key_uses_dtype_and_values(projector):
    matrix = np.eye(3)
    original = projector.image(XR, YR, 3, ZR, matrix)
    assert projector.image(XR, YR, 3, ZR, matrix.copy()) is original
    alternate = projector.image(XR, YR, 3, ZR, matrix.view(np.int64))
    assert alternate.value.dtype == np.int64
    matrix[0, 0] = -1
    assert projector.image(XR, YR, 3, ZR, matrix) is not original


def test_axis_helpers_preserve_orientation(projector):
    np.testing.assert_array_equal(projector.image_xz(XR, YR, 3).value, np.eye(3)[:, [0, 2, 1]])
    np.testing.assert_array_equal(projector.image_yz(XR, YR, 3).value, np.eye(3)[:, [1, 2, 0]])
