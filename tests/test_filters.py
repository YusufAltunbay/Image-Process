import numpy as np
import pytest

from anonymize import anonymize, mosaic_region
from anonymize.filters import (gaussian_cv, gaussian_manual, mean_cv, mean_manual,
                               median_cv, median_manual)

RNG = np.random.default_rng(0)
COLOR = RNG.integers(0, 256, (40, 50, 3), dtype=np.uint8)
GRAY = RNG.integers(0, 256, (40, 50), dtype=np.uint8)


@pytest.mark.parametrize("img", [COLOR, GRAY], ids=["color", "gray"])
@pytest.mark.parametrize("k", [3, 5, 9, 21])
@pytest.mark.parametrize("cv,manual,tol", [
    (gaussian_cv, gaussian_manual, 2),   # cv2 sabit nokta çekirdek kullanır -> küçük fark
    (mean_cv, mean_manual, 1),
    (median_cv, median_manual, 0),
])
def test_manual_matches_opencv(img, k, cv, manual, tol):
    a, b = cv(img, k).astype(int), manual(img, k).astype(int)
    assert a.shape == b.shape
    assert np.abs(a - b).max() <= tol


def test_kernel_larger_than_region():
    small = COLOR[:5, :7]
    for fn in (gaussian_manual, mean_manual, median_manual):
        assert fn(small, 31).shape == small.shape


def test_even_kernel_becomes_odd():
    assert (mean_manual(COLOR, 4) == mean_manual(COLOR, 5)).all()


def test_invalid_kernel():
    with pytest.raises(ValueError):
        mean_manual(COLOR, 0)


@pytest.mark.parametrize("method", ["gaussian", "mean", "median"])
@pytest.mark.parametrize("impl", ["cv", "manual"])
def test_outside_box_unchanged_and_inside_changed(method, impl):
    out = anonymize(COLOR, [(10, 10, 20, 20)], method, 9, impl=impl)
    mask = np.zeros(COLOR.shape[:2], bool)
    mask[10:30, 10:30] = True
    assert (out[~mask] == COLOR[~mask]).all()
    assert not (out[mask] == COLOR[mask]).all()


def test_no_leak_from_outside_box():
    img = np.zeros((40, 40), np.uint8)
    img[:, :20] = 255  # sol yarı beyaz, kutu sağ yarıda
    for method in ("gaussian", "mean", "median"):
        for impl in ("cv", "manual"):
            out = anonymize(img, [(20, 0, 20, 40)], method, 15, impl=impl)
            assert (out[:, 20:] == 0).all(), (method, impl)


def test_constant_image_stays_constant():
    img = np.full((30, 30, 3), 77, np.uint8)
    for method in ("gaussian", "mean", "median"):
        assert (anonymize(img, [(5, 5, 20, 20)], method, 7, impl="manual") == 77).all()


def test_float_boxes_and_empty_boxes():
    out = anonymize(COLOR, [(10.4, 10.6, 20.2, 20.2), (0, 0, 0, 0)], "mean", 5)
    assert out.shape == COLOR.shape
    assert (anonymize(COLOR, [], "mean", 5) == COLOR).all()


def test_input_not_modified():
    before = COLOR.copy()
    anonymize(COLOR, [(0, 0, 50, 40)], "median", 9, impl="manual")
    assert (COLOR == before).all()


def test_unknown_method_and_impl():
    with pytest.raises(ValueError):
        anonymize(COLOR, [], "yok")
    with pytest.raises(ValueError):
        anonymize(COLOR, [(0, 0, 5, 5)], "mean", 5, impl="x")


def test_mosaic_ragged_edges_and_rounding():
    region = np.array([[0, 1, 255], [0, 2, 255]], np.uint8)  # 2x3, blok 2 -> son blok 1 genişlik
    out = mosaic_region(region, 2)
    assert (out[:, :2] == 1).all()      # ortalama (0+1+0+2)/4 = 0.75 -> yuvarlanır 1
    assert (out[:, 2] == 255).all()


def test_mosaic_gray_and_invalid():
    assert mosaic_region(GRAY, 8).shape == GRAY.shape
    with pytest.raises(ValueError):
        mosaic_region(GRAY, 0)


def test_median_cv_falls_back_for_non_uint8():
    f = COLOR.astype(np.float32)
    out = median_cv(f, 9)
    assert out.dtype == np.float32 and (out == median_manual(f, 9)).all()
