import numpy as np
import pytest

from anonymize import anonymize
from anonymize.motion import convolve2d, motion_kernel, motion_region
from anonymize.shuffle import shuffle_region

RNG = np.random.default_rng(2)
IMG = RNG.integers(0, 256, (120, 160, 3), dtype=np.uint8)
GRAY = IMG[..., 0]


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 135, 200])
def test_motion_kernel_normalized_and_symmetric(angle):
    k = motion_kernel(11, angle)
    assert k.sum() == pytest.approx(1.0) and (k >= 0).all()
    assert np.allclose(k, k[::-1, ::-1])      # merkeze göre simetrik


def test_motion_kernel_directions():
    h = motion_kernel(9, 0)
    assert (h[4] > 0).all() and h[[0, 8]].sum() == 0
    v = motion_kernel(9, 90)
    assert (v[:, 4] > 0).all() and v[:, [0, 8]].sum() == 0


@pytest.mark.parametrize("img", [IMG, GRAY], ids=["color", "gray"])
@pytest.mark.parametrize("angle", [0, 45, 90])
@pytest.mark.parametrize("k", [3, 15])
def test_motion_cv_matches_manual(img, angle, k):
    r = img[:50, :60]
    a = motion_region(r, k, angle, "cv").astype(int)
    b = motion_region(r, k, angle, "manual").astype(int)
    assert np.abs(a - b).max() <= 2


def test_motion_blurs_along_direction_only():
    img = np.zeros((21, 21), np.uint8)
    img[:, 10] = 255                              # dikey çizgi
    h = motion_region(img, 9, 0, "manual")        # yatay bulanıklık çizgiyi yayar
    v = motion_region(img, 9, 90, "manual")       # dikey bulanıklık çizgiyi korur
    assert h[10, 8] > 0 and v[10, 8] == 0
    assert (v[5:16, 10] == 255).all()


def test_shuffle_preserves_multiset_per_block_and_changes_pixels():
    r = RNG.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    out = shuffle_region(r, 8, seed=1)
    assert not (out == r).all()
    for y in (0, 8):
        for x in (0, 8):
            a = np.sort(r[y:y + 8, x:x + 8].reshape(-1, 3), axis=0)
            b = np.sort(out[y:y + 8, x:x + 8].reshape(-1, 3), axis=0)
            assert (a == b).all()


def test_shuffle_deterministic_ragged_gray():
    r = RNG.integers(0, 256, (13, 10), dtype=np.uint8)
    assert (shuffle_region(r, 4, 3) == shuffle_region(r, 4, 3)).all()
    assert not (shuffle_region(r, 4, 3) == shuffle_region(r, 4, 4)).all()
    assert shuffle_region(r, 4).shape == r.shape
    with pytest.raises(ValueError):
        shuffle_region(r, 0)


@pytest.mark.parametrize("method,kw", [("motion", {"angle": 30}), ("motion", {"impl": "manual"}),
                                       ("shuffle", {"seed": 5})])
def test_no_leak_and_changed(method, kw):
    out = anonymize(IMG, [(40, 30, 60, 50)], method, 9, **kw)
    mask = np.zeros(IMG.shape[:2], bool)
    mask[30:80, 40:100] = True
    assert (out[~mask] == IMG[~mask]).all()
    assert not (out[mask] == IMG[mask]).all()


def test_adaptive_scales_with_box_size():
    small, big = (10, 10, 20, 20), (50, 40, 100, 70)
    out = anonymize(IMG, [small, big], "adaptive", 0.2, base="mosaic")
    # küçük kutu: blok max(3, round(.2*20)=4)=4 ; büyük: round(.2*70)=14
    s = out[10:30, 10:30]; assert (s[:4, :4] == s[0, 0]).all() and not (s[:8, :8] == s[0, 0]).all()
    b = out[40:110, 50:150]; assert (b[:14, :14] == b[0, 0]).all()


def test_adaptive_overlap_never_restores_original():
    """Çakışan kutularda sonraki kutu önceki kutunun sansürünü açmaz (sıralı, çıktı üzerinde uygulanır)."""
    boxes = [(10, 10, 60, 60), (40, 40, 60, 60)]
    out = anonymize(IMG, boxes, "adaptive", 0.25, base="gaussian")
    only1 = anonymize(IMG, [boxes[0]], "adaptive", 0.25, base="gaussian")
    assert (out[10:40, 10:70] == only1[10:40, 10:70]).all()      # yalnızca birinci kutuya ait bölge aynı
    assert not (out[40:70, 40:70] == IMG[40:70, 40:70]).all()     # çakışma bölgesi anonim


def test_adaptive_forwards_kwargs_and_validates():
    out = anonymize(IMG, [(30, 30, 80, 60)], "adaptive", 0.2, base="median", shape="ellipse", feather=0.1, expand=0.2)
    assert out.shape == IMG.shape and (out[:15] == IMG[:15]).all()   # kutu y=24, pay ~6
    for bad in ({"base": "adaptive"}, {"base": "yok"}):
        with pytest.raises(ValueError):
            anonymize(IMG, [(0, 0, 9, 9)], "adaptive", 0.2, **bad)
    with pytest.raises(ValueError):
        anonymize(IMG, [(0, 0, 9, 9)], "adaptive", 0)


def test_adaptive_min_strength_on_tiny_box():
    out = anonymize(IMG, [(5, 5, 2, 2), (0, 0, 0, 0)], "adaptive", 0.2, base="gaussian")
    assert out.shape == IMG.shape
