import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from anonymize import METHODS
from ui.support import (SPECS, call_args, clean_boxes, decode_image, draw_boxes, encode_png, final_boxes, run,
                        split_view)

RNG = np.random.default_rng(7)
IMG = RNG.integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_specs_cover_all_methods_and_defaults_valid():
    assert set(SPECS) == set(METHODS)
    for s in SPECS.values():
        assert s.lo <= s.default <= s.hi


@pytest.mark.parametrize("method", list(SPECS))
@pytest.mark.parametrize("shape,feather", [("rect", 0.0), ("ellipse", 0.2)])
def test_run_every_method_no_leak(method, shape, feather):
    boxes = final_boxes([(40, 30, 50, 50), (110, 60, 30, 40)], IMG.shape[:2], 0.2)
    r = run(IMG, boxes, method, SPECS[method].default, shape=shape, feather=feather, base="gaussian")
    assert r["out"].shape == IMG.shape and r["leak_px"] == 0
    assert not (r["out"] == IMG).all()


@pytest.mark.parametrize("impl", ["cv", "manual"])
@pytest.mark.parametrize("base", ["mosaic", "gaussian", "mean", "median", "motion", "shuffle"])
def test_adaptive_every_base_and_impl(base, impl):
    boxes = final_boxes([(40, 30, 60, 60)], IMG.shape[:2], 0.2)
    r = run(IMG, boxes, "adaptive", 0.2, base=base, impl=impl, angle=30, seed=1, feather=0.1)
    assert r["leak_px"] == 0


def test_call_args_only_passes_supported_kwargs():
    assert "impl" not in call_args("mosaic", 8, impl="manual")[1]
    assert "blocks" in call_args("mosaic", 8, blocks=8)[1] and "blocks" not in call_args("gaussian", 9, blocks=8)[1]
    assert call_args("motion", 15, angle=45)[1]["angle"] == 45.0
    assert call_args("shuffle", 8, seed=3)[1]["seed"] == 3
    s, kw = call_args("adaptive", 0.3, base="mosaic", impl="manual")
    assert s == 0.3 and kw["base"] == "mosaic" and "impl" not in kw
    assert isinstance(call_args("gaussian", 31.0)[0], int)


def test_boxes_cleaning_and_single_expansion():
    rows = [(10, 10, 40, 40), (float("nan"), 1, 2, 3), (5, 5, 0, 10), (None, 1, 2, 3), ("a", 1, 2, 3)]
    assert clean_boxes(rows, IMG.shape[:2]) == [(10, 10, 40, 40)]
    (x, y, w, h), = final_boxes([(40, 40, 40, 40)], IMG.shape[:2], 0.2)
    assert (w, h) == (48, 48)                      # %20 yalnızca bir kez
    assert final_boxes([], IMG.shape[:2], 0.2) == []
    assert final_boxes([(500, 500, 10, 10)], IMG.shape[:2], 0.2) == []   # görüntü dışı


def test_empty_boxes_run():
    r = run(IMG, [], "mosaic", 16)
    assert (r["out"] == IMG).all() and r["leak_px"] == 0 and np.isnan(r["psnr_in"])


def test_encode_decode_roundtrip_and_bad_data():
    assert (decode_image(encode_png(IMG)) == IMG).all()
    assert decode_image(b"not an image") is None


def test_split_and_draw():
    after = np.zeros_like(IMG)
    v = split_view(IMG, after, 0.5)
    assert v.shape == IMG.shape and (v[:, :70] == IMG[:, :70]).all() and (v[:, 90:] == 0).all()
    assert split_view(IMG, after, 0.0).shape == IMG.shape and split_view(IMG, after, 1.0).shape == IMG.shape
    d = draw_boxes(IMG, [(10, 10, 30, 30)])
    assert not (d == IMG).all() and (IMG == IMG).all()


# ---- uçtan uca (Streamlit AppTest, başsız)
def _app():
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_app_starts_and_renders_sample():
    at = _app()
    assert not at.exception
    assert [m.label for m in at.metric][:2] == ["Kutu sayısı", "Süre"]
    assert at.metric[4].label == "Sızıntı (px)" and at.metric[4].value == "0"


@pytest.mark.parametrize("method", list(SPECS))
def test_app_every_method(method):
    at = _app()
    at.sidebar.selectbox[0].select(method).run()
    assert not at.exception, method
    assert at.metric[4].value == "0"


def test_app_ellipse_feather_and_expand():
    at = _app()
    for r in at.sidebar.radio:
        if r.options == ["rect", "ellipse"]:
            r.set_value("ellipse")
    at.run()
    assert not at.exception and at.metric[4].value == "0"


def test_sample_image_detects_a_face():
    at = _app()
    assert int(at.metric[0].value) >= 1       # data/lena.jpg (ilk örnek) üzerinde YuNet en az 1 yüz bulur


@pytest.mark.parametrize("tracker", ["template", "yok"])
@pytest.mark.parametrize("method,opts", [("mosaic", {}), ("gaussian", {"impl": "cv"}), ("adaptive", {"base": "mosaic"})])
def test_anonymize_video(tmp_path, tracker, method, opts):
    import cv2
    from detection import get_detector
    from ui.support import anonymize_video
    out = tmp_path / "o.mp4"
    st_ = anonymize_video("data/test_pan.mp4", out, get_detector("yunet"), method,
                          0.2 if method == "adaptive" else 16, tracker=tracker, shape="ellipse", feather=0.1, **opts)
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    assert st_["frames"] == 60 and n == 60


def test_empty_bytes_and_missing_file_messages():
    from ui.support import decode_image
    assert decode_image(b"") is None
    at = _app()
    at.radio[0].set_value("Dosya yükle").run()
    assert not at.exception and any("yükleyin" in i.value for i in at.info)


def test_run_skips_full_image_ssim():
    r = run(IMG, [(10, 10, 40, 40)], "mosaic", 8)
    assert np.isnan(r["ssim_full"]) and np.isfinite(r["ssim_in"])


def test_reencode_h264_roundtrip(tmp_path):
    import shutil
    import cv2
    from ui.support import reencode_h264
    if not shutil.which("ffmpeg"):
        assert reencode_h264("data/test_pan.mp4", tmp_path / "x.mp4") is False
        return
    assert reencode_h264("data/test_pan.mp4", tmp_path / "x.mp4") is True
    cap = cv2.VideoCapture(str(tmp_path / "x.mp4"))
    assert cap.read()[0]
    assert reencode_h264(tmp_path / "yok.mp4", tmp_path / "y.mp4") is False and not (tmp_path / "y.mp4").exists()
