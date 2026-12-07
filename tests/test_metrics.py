import numpy as np
import pytest

from anonymize import anonymize
from evaluation import box_metrics, leakage, psnr, run_sweep, ssim, summarize

RNG = np.random.default_rng(3)
IMG = RNG.integers(0, 256, (100, 120, 3), dtype=np.uint8)
BOXES = [(20, 20, 40, 40), (70, 50, 30, 30)]


def test_psnr_identical_and_known_value():
    assert psnr(IMG, IMG) == float("inf")
    a = np.zeros((10, 10), np.uint8); b = np.full((10, 10), 255, np.uint8)
    assert psnr(a, b) == pytest.approx(0.0)
    b = np.full((10, 10), 1, np.uint8)
    assert psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2))


def test_ssim_identical_and_decreases():
    assert ssim(IMG, IMG) == pytest.approx(1.0)
    blurred = anonymize(IMG, [(0, 0, 120, 100)], "gaussian", 21)
    assert ssim(IMG, blurred) < 0.5
    assert np.isnan(ssim(IMG[:2], IMG[:2]))
    assert ssim(IMG[:5, :6], IMG[:5, :6]) == pytest.approx(1.0)   # küçük pencere


def test_shape_mismatch():
    with pytest.raises(ValueError):
        psnr(IMG, IMG[:10])
    with pytest.raises(ValueError):
        ssim(IMG, IMG[:10])


def test_box_metrics_inside_vs_outside():
    out = anonymize(IMG, BOXES, "mosaic", 16)
    m = box_metrics(IMG, out, BOXES)
    assert m["leak_px"] == 0 and m["ssim_in"] < m["ssim_full"] < 1.0
    assert np.isfinite(m["psnr_in"])


def test_leakage_detects_outside_change_and_respects_expand():
    out = IMG.copy(); out[0, 0] += 1
    assert leakage(IMG, out, BOXES) == 1
    out = anonymize(IMG, BOXES, "mean", 9, expand=0.3)
    assert leakage(IMG, out, BOXES, expand=0.3) == 0
    assert leakage(IMG, out, BOXES, expand=0.0) > 0       # expand yanlış verilirse sızıntı görünür


def test_stronger_means_lower_ssim_in():
    s = [box_metrics(IMG, anonymize(IMG, BOXES, "gaussian", k), BOXES)["ssim_in"] for k in (5, 21, 51)]
    assert s[0] >= s[1] >= s[2]


def test_gray_float_and_empty():
    g = IMG[..., 0].astype(np.float32) / 255
    out = anonymize(g, BOXES, "mean", 9)
    m = box_metrics(g, out, BOXES)
    assert m["leak_px"] == 0 and np.isfinite(m["psnr_in"])
    m = box_metrics(IMG, IMG, [])
    assert np.isnan(m["psnr_in"]) and m["ssim_full"] == pytest.approx(1.0)


def test_run_sweep_and_summary():
    grid = {"mosaic": [4, 16], "gaussian": [5, 21]}
    df = run_sweep([(IMG, BOXES), (IMG[::-1].copy(), BOXES)], grid, extra_metrics=[lambda o, a, b: {"x": 1}])
    assert len(df) == 2 * 4 and (df["leak_px"] == 0).all() and (df["x"] == 1).all()
    sm = summarize(df)
    assert len(sm) == 4 and set(sm["method"]) == {"mosaic", "gaussian"}
    big = sm[(sm.method == "mosaic") & (sm.strength == 16)].ssim_in.item()
    small = sm[(sm.method == "mosaic") & (sm.strength == 4)].ssim_in.item()
    assert big < small


def test_sweep_method_kwargs_and_expand():
    df = run_sweep([(IMG, BOXES)], {"gaussian": [9]}, expand=0.2, method_kwargs={"gaussian": {"shape": "ellipse"}})
    assert df.leak_px.iloc[0] == 0


def test_unchanged_box_counts_in_average_with_cap():
    out = anonymize(IMG, [BOXES[0]], "mosaic", 16)
    m = box_metrics(IMG, out, BOXES)          # ikinci kutu değişmedi -> 100 dB
    only = box_metrics(IMG, out, [BOXES[0]])
    assert m["psnr_in"] == pytest.approx((only["psnr_in"] + 100.0) / 2)


def test_summarize_ignores_inf_in_extra_metrics():
    df = run_sweep([(IMG, BOXES)] * 2, {"mean": [5]}, extra_metrics=[lambda o, a, b: {"v": float("inf")}])
    assert np.isnan(summarize(df)["v"].iloc[0])


@pytest.mark.parametrize("method", ["mosaic", "gaussian", "median", "adaptive"])
def test_leakage_accounts_for_outward_feather(method):
    kw = {"base": "gaussian"} if method == "adaptive" else {}
    s = 0.2 if method == "adaptive" else 15
    out = anonymize(IMG, BOXES, method, s, shape="ellipse", feather=0.25, expand=0.1, **kw)
    assert leakage(IMG, out, BOXES, expand=0.1, feather=0.25) == 0
    assert leakage(IMG, out, BOXES, expand=0.1, feather=0.0) > 0      # yumuşatma payı hesaba katılmazsa görünür
    assert box_metrics(IMG, out, BOXES, 0.1, 0.25)["leak_px"] == 0
    df = run_sweep([(IMG, BOXES)], {method: [s]}, expand=0.1, method_kwargs={method: {"shape": "ellipse", "feather": 0.25, **kw}})
    assert df.leak_px.iloc[0] == 0
