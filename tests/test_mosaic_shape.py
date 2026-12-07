import numpy as np
import pytest

from anonymize.mosaic import mosaic, mosaic_region, shape_mask

rng = np.random.default_rng(3)
IMG = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
BOX = (50, 40, 80, 100)  # x, y, w, h


def _inside_mask():
    m = np.zeros((200, 200), bool)
    x, y, w, h = BOX
    m[y:y + h, x:x + w] = shape_mask(h, w, "ellipse") > 0
    return m


def test_ellipse_keeps_box_corners_and_outside():
    out = mosaic(IMG, [BOX], 8, shape="ellipse")
    x, y, w, h = BOX
    assert np.array_equal(out[y, x], IMG[y, x])  # kutu köşesi elips dışında
    assert np.array_equal(out[:30], IMG[:30])


@pytest.mark.parametrize("feather", [0.0, 0.1, 0.3])
def test_inside_shape_is_fully_mosaicked(feather):
    """Yumuşatma ne olursa olsun şeklin içi saf mozaik olmalı (mahremiyet garantisi)."""
    out = mosaic(IMG, [BOX], 8, shape="ellipse", feather=feather)
    x, y, w, h = BOX
    ref = IMG.copy()
    ref[y:y + h, x:x + w] = mosaic_region(IMG[y:y + h, x:x + w], 8)
    inside = _inside_mask()
    assert np.array_equal(out[inside], ref[inside])


def test_feather_only_spreads_outward():
    hard = mosaic(IMG, [BOX], 8, shape="rect")
    soft = mosaic(IMG, [BOX], 8, shape="rect", feather=0.2)
    x, y, w, h = BOX
    assert np.array_equal(soft[y:y + h, x:x + w], hard[y:y + h, x:x + w])
    assert not np.array_equal(soft[y - 5:y, x:x + w], IMG[y - 5:y, x:x + w])  # dışarıda geçiş var
    assert np.array_equal(soft[:5], IMG[:5])  # uzakta değişiklik yok


def test_box_at_image_border_with_feather():
    out = mosaic(IMG, [(170, 170, 50, 50)], 8, shape="ellipse", feather=0.3)
    assert out.shape == IMG.shape
