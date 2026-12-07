"""Eliptik maske ve dışa doğru kenar yumuşatma (tüm yöntemler için ortak çekirdek)."""
import numpy as np
import pytest

from anonymize import anonymize
from anonymize.core import affected_rect, shape_mask

RNG = np.random.default_rng(1)
IMG = RNG.integers(0, 256, (120, 120, 3), dtype=np.uint8)
BOX = (40, 40, 40, 40)
METHODS = ["mosaic", "gaussian", "mean", "median", "motion", "shuffle"]


def test_shape_mask_basics():
    assert (shape_mask(10, 12, "rect") == 1).all()
    m = shape_mask(41, 41, "ellipse")
    assert m[20, 20] == 1 and m[0, 0] == 0
    assert m.sum() == pytest.approx(np.pi * 20.5 ** 2, rel=0.05)
    with pytest.raises(ValueError):
        shape_mask(5, 5, "daire")


def test_invalid_params():
    with pytest.raises(ValueError):
        anonymize(IMG, [BOX], "mosaic", 8, shape="x")
    with pytest.raises(ValueError):
        anonymize(IMG, [BOX], "gaussian", 9, feather=-0.1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("feather", [0.0, 0.2])
def test_ellipse_corners_and_far_outside_untouched(method, feather):
    out = anonymize(IMG, [BOX], method, 9, shape="ellipse", feather=feather)
    ax1, ay1, ax2, ay2 = affected_rect(BOX, IMG.shape, 0.0, feather)
    m = np.ones(IMG.shape[:2], bool)
    m[ay1:ay2, ax1:ax2] = False
    assert (out[m] == IMG[m]).all()                 # pay dışında hiçbir değişiklik yok
    if feather == 0:
        assert (out[40, 40] == IMG[40, 40]).all()   # elips köşesi orijinal (yumuşatma köşeye de yayılabilir)
    assert not (out[60, 60] == IMG[60, 60]).all()   # merkez değişmiş


@pytest.mark.parametrize("method", ["gaussian", "mean", "median", "motion"])
@pytest.mark.parametrize("shape", ["rect", "ellipse"])
@pytest.mark.parametrize("feather", [0.1, 0.3])
def test_inside_shape_equals_hard_result(method, shape, feather):
    """Yumuşatma şeklin içini asla değiştirmez: içi sert (feather=0) sonuçla birebir aynı olmalı."""
    hard = anonymize(IMG, [BOX], method, 9, shape=shape)
    soft = anonymize(IMG, [BOX], method, 9, shape=shape, feather=feather)
    inside = np.zeros(IMG.shape[:2], bool)
    x, y, w, h = BOX
    inside[y:y + h, x:x + w] = shape_mask(h, w, shape) > 0
    assert (soft[inside] == hard[inside]).all()


@pytest.mark.parametrize("method", METHODS)
def test_feather_spreads_only_outward_and_is_bounded(method):
    soft = anonymize(IMG, [BOX], method, 9, feather=0.25)
    x1, y1, x2, y2 = affected_rect(BOX, IMG.shape, 0.0, 0.25)
    assert (x1, y1, x2, y2) == (30, 30, 90, 90)                    # r = round(.25*40) = 10
    assert not (soft[32:38, 40:80] == IMG[32:38, 40:80]).all()      # dışarıda geçiş bölgesi var
    assert (soft[:25] == IMG[:25]).all() and (soft[95:] == IMG[95:]).all()


def test_gray_dtypes_border_and_tiny_boxes():
    g = IMG[..., 0]
    assert anonymize(g, [BOX], "mean", 9, shape="ellipse", feather=0.3).shape == g.shape
    f = IMG.astype(np.float32)
    assert anonymize(f, [BOX], "gaussian", 9, shape="ellipse", feather=0.2).dtype == np.float32
    u = IMG.astype(np.uint16) * 200
    assert anonymize(u, [BOX], "mean", 9, feather=0.2).dtype == np.uint16
    out = anonymize(IMG, [(0, 0, 1, 1), (100, 100, 40, 40), (5, 5, 1, 30), (-10, -10, 20, 20)], "mean", 5,
                    shape="ellipse", feather=1.0, expand=0.2)
    assert out.shape == IMG.shape


def test_default_is_unchanged_hard_rect():
    a = anonymize(IMG, [BOX], "mosaic", 8)
    b = anonymize(IMG, [BOX], "mosaic", 8, shape="rect", feather=0)
    assert (a == b).all()
