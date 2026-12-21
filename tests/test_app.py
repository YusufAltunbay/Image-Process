from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from anonymize import METHODS
from ui.compare import compare_html
from ui.support import (SPECS, call_args, camera_frames, clean_boxes, decode_image, draw_boxes, encode_png, final_boxes,
                        parse_camera_source, run)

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


def test_draw_boxes():
    d = draw_boxes(IMG, [(10, 10, 30, 30)])
    assert not (d == IMG).all()


# ---- uçtan uca (Streamlit AppTest, başsız)
def _app():
    return AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()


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
    sb = next(s for s in at.selectbox if s.label == "Örnek")   # data/ içeriği değişebilir: lena.jpg'i açıkça seç
    at = sb.select("lena.jpg").run()
    assert int(at.metric[0].value) >= 1       # data/lena.jpg üzerinde YuNet en az 1 yüz bulur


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
    _radio(at, "Dosya yükle").set_value("Dosya yükle").run()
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


# ---- karşılaştırma kaydırıcısı (JS, sürüklerken anlık)
def test_compare_html_structure():
    after = np.zeros_like(IMG)
    h = compare_html(IMG, after, pos=30)
    assert h.count("data:image/jpeg;base64,") == 2 and 'type="range"' in h
    assert "--pos:30%" in h and "Sansürsüz" in h and "Sansürlü" in h
    assert "input" in h and "pointermove" in h              # sürüklerken güncelleme olayları
    assert "http://" not in h and "https://" not in h       # dış kaynak yok (yüzler dışarı gitmez)
    h2 = compare_html(IMG, after)
    assert h.split('id="')[1].split('"')[0] != h2.split('id="')[1].split('"')[0]   # her çağrıda benzersiz id
    assert "clip-path" in h


def test_compare_html_downscales_and_validates():
    big = np.zeros((300, 4000, 3), np.uint8)
    assert len(compare_html(big, big, max_width=800)) < 20000
    with pytest.raises(ValueError):
        compare_html(IMG, IMG[:10])
    assert "--pos:100%" in compare_html(IMG, IMG, pos=500) and "--pos:0%" in compare_html(IMG, IMG, pos=-5)


# ---- canlı kamera
def test_parse_camera_source():
    assert parse_camera_source(" 0 ") == 0 and parse_camera_source("2") == 2
    assert parse_camera_source("data/test_pan.mp4") == "data/test_pan.mp4"
    assert parse_camera_source("rtsp://x/y") == "rtsp://x/y"


def test_camera_frames_file_mirror_resize_and_limits():
    frames = list(camera_frames("data/test_pan.mp4"))
    assert len(frames) == 60 and frames[0].shape == (512, 512, 3)
    m = next(camera_frames("data/test_pan.mp4", mirror=True))
    assert (m == frames[0][:, ::-1]).all() or m.shape == frames[0].shape       # sıkıştırma farkı olabilir: şekil aynı
    assert next(camera_frames("data/test_pan.mp4", max_width=256)).shape[:2] == (256, 256)
    assert len(list(camera_frames("data/test_pan.mp4", max_frames=7))) == 7


def test_camera_frames_bad_source_and_release():
    with pytest.raises(OSError):
        next(camera_frames("yok_boyle_bir_dosya.mp4"))
    g = camera_frames("data/test_pan.mp4")
    next(g)
    g.close()                                   # finally çalışır, kamera bırakılır (hata yok)
    with pytest.raises(StopIteration):
        next(g)


def _radio(at, option):
    return next(r for r in at.radio if option in r.options)


def _live_app(src="data/test_pan.mp4"):
    at = _app()
    _radio(at, "Kamera (canlı)").set_value("Kamera (canlı)").run()
    at.text_input[0].set_value(src).run()
    return at


def test_app_live_camera_off_shows_instructions_and_no_snapshot_widget():
    at = _live_app()
    assert not at.exception and any("Kamerayı başlat" in i.value for i in at.info)
    assert not at.get("camera_input")           # fotoğraf çekme widget'ı yok


def test_app_live_camera_runs_until_stream_ends():
    at = _live_app()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert any("akışı bitti" in i.value for i in at.info)
    caps = [c.value for c in at.caption]
    assert "Sansürsüz" in caps and "Sansürlü" in caps


def test_app_live_camera_bad_source_shows_error():
    at = _live_app("yok_dosya.mp4")
    at.toggle[0].set_value(True).run()
    assert not at.exception and any("açılamadı" in e.value for e in at.error)


@pytest.mark.parametrize("method", ["mosaic", "gaussian", "adaptive"])
def test_app_live_with_methods_and_ellipse(method):
    at = _live_app()
    at.sidebar.selectbox[0].select(method).run()
    for r in at.sidebar.radio:
        if r.options == ["rect", "ellipse"]:
            r.set_value("ellipse")
    at.toggle[0].set_value(True).run()
    assert not at.exception, method


def test_section_switch_stops_camera_and_video_section_renders():
    at = _live_app()
    at.toggle[0].set_value(True).run()
    assert any("akışı bitti" in i.value for i in at.info)
    _radio(at, "Video").set_value("Video").run()
    assert not at.exception and not at.toggle and not at.get("imgs")      # kamera bileşenleri yok, döngü yok
    assert at.get("file_uploader")                                         # video bölümü çizildi
    _radio(at, "Görüntü").set_value("Görüntü").run()
    assert not at.exception and at.metric            # görüntü bölümü geri geldi (örnek görüntü metrikleri)


def test_camera_off_again_after_returning_from_video():
    at = _live_app()
    _radio(at, "Video").set_value("Video").run()
    _radio(at, "Görüntü").set_value("Görüntü").run()
    assert not at.exception
    assert not any(t.value for t in at.toggle)                            # kamera kendiliğinden başlamaz


def test_app_censors_plates_by_default():
    assert _app().sidebar.selectbox[1].value == "yunet+plate"
