import numpy as np
import pytest

from anonymize import anonymize
from anonymize.core import make_mask

RNG = np.random.default_rng(1)
IMG = RNG.integers(0, 256, (80, 80, 3), dtype=np.uint8)
BOX = [(20, 20, 40, 40)]


def test_rect_hard_mask_all_ones():
    assert (make_mask(10, 12) == 1).all()


def test_ellipse_hard_mask_shape():
    m = make_mask(41, 41, "ellipse")
    assert m[20, 20] == 1 and m[0, 0] == 0 and m[0, 40] == 0
    assert m[20, 0] == 1 or m[20, 1] == 1          # kenar ortası içeride
    assert m.sum() == pytest.approx(np.pi * 20.5 ** 2, rel=0.05)


@pytest.mark.parametrize("shape", ["rect", "ellipse"])
def test_feather_is_monotonic_and_bounded(shape):
    m = make_mask(40, 60, shape, 0.5)
    assert m.min() >= 0 and m.max() <= 1
    assert m[20, 30] == 1                           # merkez tam
    row = m[20, :30]
    assert (np.diff(row) >= -1e-6).all()            # kenardan merkeze artan
    assert m[20, 0] < 0.5                           # kenar yumuşak


def test_invalid_params():
    with pytest.raises(ValueError):
        make_mask(5, 5, "daire")
    with pytest.raises(ValueError):
        make_mask(5, 5, "rect", 1.5)
    with pytest.raises(ValueError):
        anonymize(IMG, BOX, "mosaic", 8, shape="x")


@pytest.mark.parametrize("method", ["mosaic", "gaussian", "mean", "median"])
@pytest.mark.parametrize("feather", [0.0, 0.4])
def test_ellipse_corners_and_outside_untouched(method, feather):
    out = anonymize(IMG, BOX, method, 9, shape="ellipse", feather=feather)
    assert (out[:20] == IMG[:20]).all() and (out[60:] == IMG[60:]).all()
    assert (out[:, :20] == IMG[:, :20]).all() and (out[:, 60:] == IMG[:, 60:]).all()
    assert (out[20, 20] == IMG[20, 20]).all()       # köşe orijinal
    assert not (out[40, 40] == IMG[40, 40]).all()   # merkez değişmiş


def test_feather_blends_between_original_and_processed():
    full = anonymize(IMG, BOX, "mean", 15)
    soft = anonymize(IMG, BOX, "mean", 15, feather=0.5)
    assert (soft[40, 40] == full[40, 40]).all()     # merkez tam anonim
    px = IMG[21, 40].astype(int); fu = full[21, 40].astype(int); so = soft[21, 40].astype(int)
    assert (np.minimum(px, fu) - 1 <= so).all() and (so <= np.maximum(px, fu) + 1).all()


def test_gray_and_dtypes_and_default_unchanged():
    g = IMG[..., 0]
    assert anonymize(g, BOX, "mean", 9, shape="ellipse", feather=0.3).shape == g.shape
    f = IMG.astype(np.float32)
    assert anonymize(f, BOX, "gaussian", 9, shape="ellipse").dtype == np.float32
    assert (anonymize(IMG, BOX, "mosaic", 8) == anonymize(IMG, BOX, "mosaic", 8, shape="rect", feather=0)).all()


def test_tiny_and_clipped_boxes():
    out = anonymize(IMG, [(0, 0, 1, 1), (70, 70, 30, 30), (5, 5, 1, 30)], "mean", 5,
                    shape="ellipse", feather=1.0, expand=0.2)
    assert out.shape == IMG.shape
