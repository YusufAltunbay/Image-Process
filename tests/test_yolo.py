"""YOLO tespitçisi: ağırlık gerektirmeyen testler (sahte onnxruntime oturumu)."""
import numpy as np
import pytest

from detection import get_detector
from detection.plate import CombinedDetector
from detection.yolo import COCO_IDS, YoloDetector, decode, letterbox

NC = 80


def raw_output(dets, n=8400):
    """dets: (cx, cy, w, h, sınıf_adı, skor) listesi -> (1, 84, n) YOLOv8 çıktısı."""
    out = np.zeros((1, 4 + NC, n), np.float32)
    for i, (cx, cy, w, h, cls, sc) in enumerate(dets):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + COCO_IDS[cls], i] = sc
    return out


class FakeSession:
    def __init__(self, out):
        self.out, self.last = out, None

    def get_inputs(self):
        return [type("I", (), {"name": "images"})()]

    def run(self, _names, feed):
        self.last = feed["images"]
        return [self.out]


def test_letterbox_geometry():
    img = np.zeros((100, 200, 3), np.uint8)
    canvas, scale, (px, py) = letterbox(img, 640)
    assert canvas.shape == (640, 640, 3) and scale == 3.2 and (px, py) == (0, 160)
    assert canvas[0, 0, 0] == 114  # dolgu


def test_decode_maps_back_to_original_coordinates():
    # 200x100 görüntü, ölçek 3.2, pad (0,160): orijinalde (40,20,60,40) kutusu
    cx, cy, w, h = (40 + 30) * 3.2, (20 + 20) * 3.2 + 160, 60 * 3.2, 40 * 3.2
    boxes = decode(raw_output([(cx, cy, w, h, "laptop", 0.9)]), 3.2, (0, 160), (100, 200), (COCO_IDS["laptop"],))
    assert boxes == [(40, 20, 60, 40)]


def test_decode_filters_class_and_score():
    out = raw_output([(100, 100, 50, 50, "tv", 0.9), (300, 300, 50, 50, "cell phone", 0.9),
                      (500, 500, 50, 50, "laptop", 0.2)])
    ids = (COCO_IDS["laptop"], COCO_IDS["tv"])
    boxes = decode(out, 1.0, (0, 0), (640, 640), ids, 0.35)
    assert boxes == [(75, 75, 50, 50)]


def test_decode_nms_merges_duplicates():
    out = raw_output([(100, 100, 80, 80, "laptop", 0.9), (102, 101, 80, 80, "laptop", 0.8)])
    assert len(decode(out, 1.0, (0, 0), (640, 640), (COCO_IDS["laptop"],))) == 1


def test_decode_clips_to_image_and_handles_transposed_layout():
    out = raw_output([(5, 5, 40, 40, "tv", 0.9)])           # sol-üst köşeden taşıyor
    boxes = decode(out.transpose(0, 2, 1), 1.0, (0, 0), (640, 640), (COCO_IDS["tv"],))
    assert boxes == [(0, 0, 25, 25)]


def test_decode_empty_and_nonfinite():
    assert decode(raw_output([]), 1.0, (0, 0), (64, 64), (63,)) == []
    bad = raw_output([(10, 10, 5, 5, "tv", 0.9)])
    bad[0, 4 + COCO_IDS["tv"], 0] = np.nan
    assert decode(bad, 1.0, (0, 0), (64, 64), (COCO_IDS["tv"],)) == []


def test_detector_end_to_end_with_fake_session():
    cx, cy, w, h = 70 * 3.2, 40 * 3.2 + 160, 60 * 3.2, 40 * 3.2
    sess = FakeSession(raw_output([(cx, cy, w, h, "laptop", 0.9)]))
    det = YoloDetector(session=sess, screen_only=False)
    img = np.zeros((100, 200, 3), np.uint8)
    assert det.detect(img) == [(40, 20, 60, 40)]
    assert sess.last.shape == (1, 3, 640, 640) and sess.last.dtype == np.float32
    assert det.detect(img[..., 0]) == [(40, 20, 60, 40)]  # gri görüntü


def test_missing_model_and_unknown_class_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_yolo"):
        YoloDetector(model_path=tmp_path / "yok.onnx")
    with pytest.raises(ValueError, match="sınıf"):
        YoloDetector(session=FakeSession(raw_output([])), classes=("dog",))


def test_get_detector_registers_screen(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_detector("screen", model_path=tmp_path / "yok.onnx")
    assert isinstance(get_detector("screen", session=FakeSession(raw_output([]))), YoloDetector)


def test_combined_detector_combines_boxes():
    class D:
        def __init__(self, name, boxes): self.name, self._b = name, boxes
        def detect(self, img): return list(self._b)
    m = CombinedDetector(D("yunet", [(1, 2, 3, 4)]), D("screen", [(5, 6, 7, 8)]))
    assert m.detect(np.zeros((9, 9, 3), np.uint8)) == [(1, 2, 3, 4), (5, 6, 7, 8)]
    assert m.name == "yunet+screen"


def test_get_detector_combined_name(monkeypatch):
    import detection.yolo as y

    class Stub:
        name = "screen"
        def detect(self, img): return [(1, 1, 2, 2)]
    monkeypatch.setattr(y, "YoloDetector", Stub)
    d = get_detector("haar+screen")
    assert isinstance(d, CombinedDetector) and d.name == "haar+screen"
    assert get_detector("haar").name == "haar"
    with pytest.raises(ValueError, match="Bilinmeyen"):
        get_detector("haar+nope")


def test_app_screens_checkbox_disabled_without_model():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    cb = [c for c in at.checkbox if "ekran" in c.label.lower()]
    assert not at.exception and len(cb) == 1
    assert cb[0].disabled == (not (Path(__file__).resolve().parent.parent / "models" / "yolov8n.onnx").exists())


def test_decode_drops_nonfinite_coordinates():
    out = raw_output([(10, 10, 5, 5, "tv", 0.9), (100, 100, 40, 40, "tv", 0.9)])
    out[0, 0, 0] = np.nan  # ilk tespitin cx'i bozuk
    assert decode(out, 1.0, (0, 0), (640, 640), (COCO_IDS["tv"],)) == [(80, 80, 40, 40)]


@pytest.mark.parametrize("make", [lambda a: (a.astype(np.uint16) * 257), lambda a: a.astype(np.float32) / 255.0])
def test_detect_normalizes_other_dtypes(make):
    sess = FakeSession(raw_output([]))
    det = YoloDetector(session=sess)
    img = np.full((40, 60, 3), 200, np.uint8)
    det.detect(img)
    ref = sess.last.copy()
    det.detect(make(img))
    assert np.allclose(sess.last, ref, atol=1 / 255)
    assert det.detect(np.zeros((0, 0, 3), np.uint8)) == []


def test_run_video_screens_without_model_is_friendly(tmp_path):
    import subprocess, sys, os
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if (root / "models" / "yolov8n.onnx").exists():
        pytest.skip("model mevcut")
    r = subprocess.run([sys.executable, "run_video.py", "--source", str(root / "data" / "test_pan.mp4"), "--screens",
                        "--output", str(tmp_path / "o.mp4")], cwd=root, capture_output=True, text=True,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
    assert r.returncode == 2 and "export_yolo" in r.stderr and "Traceback" not in r.stderr


# ------------------------------------------------------------ yalnızca ekran bölgesi
from detection.screen import find_screen, is_screen_like  # noqa: E402


def _device(kind):
    """Gürültülü arka plan + cihaz: parlak ekran, koyu çerçeve, altında klavye/ayak."""
    rng = np.random.default_rng(0)
    img = rng.integers(90, 160, (300, 400, 3), dtype=np.uint8)
    if kind == "monitor":   # ekran+çerçeve (60,40)-(340,220), ayak (170,220)-(230,270)
        img[40:220, 60:340] = 25
        img[55:205, 75:325] = (200, 160, 60)
        img[220:270, 170:230] = 40
        return img, (60, 40, 280, 230), (60, 40, 280, 180)
    img[40:170, 80:320] = 25                       # dizüstü: ekran + çerçeve
    img[55:155, 95:305] = (210, 190, 120)
    img[170:230, 60:340] = 60                      # klavye tabanı
    return img, (60, 40, 280, 190), (80, 40, 240, 130)


@pytest.mark.parametrize("kind,cls,glass", [("monitor", "tv", (75, 55, 250, 150)), ("laptop", "laptop", (95, 55, 210, 100))])
def test_find_screen_excludes_stand_and_keyboard(kind, cls, glass):
    img, box, outer = _device(kind)   # outer: ekran + çerçeve; glass: yalnızca ekran camı
    x, y, w, h = find_screen(img, box, cls)
    t = 6
    assert x <= glass[0] + t and y <= glass[1] + t and x + w >= glass[0] + glass[2] - t and y + h >= glass[1] + glass[3] - t
    assert x >= outer[0] - t and y >= outer[1] - t and x + w <= outer[0] + outer[2] + t and y + h <= outer[1] + outer[3] + t


def test_find_screen_fallback_and_phone():
    flat = np.full((200, 300, 3), 120, np.uint8)  # çizgi yok: sınıf oranlarına düşer
    assert find_screen(flat, (0, 0, 300, 200), "laptop") == (0, 0, 300, 140)
    assert find_screen(flat, (0, 0, 300, 200), "tv") == (0, 0, 300, 176)
    assert find_screen(flat, (10, 10, 100, 180), "cell phone") == (10, 10, 100, 180)


def test_find_screen_clips_box_to_image_and_returns_ints():
    img = np.full((100, 100, 3), 120, np.uint8)
    r = find_screen(img, (-20, -20, 60, 60), "cell phone")
    assert r == (0, 0, 40, 40) and all(type(v) is int for v in r)
    assert find_screen(img, (200, 200, 30, 30), "tv") == (200, 200, 30, 30)  # tamamen dışarıda: çökmez


def test_flat_boxes_are_not_screens():
    assert not is_screen_like((0, 0, 135, 34))   # monitör ayağı/kaide
    assert not is_screen_like((0, 0, 10, 80))
    assert is_screen_like((0, 0, 238, 176)) and is_screen_like((0, 0, 60, 120))  # monitör, dikey telefon


def test_detector_returns_only_screen_and_drops_flat_boxes():
    cx, cy = 100, 100
    # (1) laptop 100x100: yalnızca üst %62; (2) yassı 'tv' kutusu (ayak): atılır; (3) telefon: tamamı
    out = raw_output([(cx, cy, 100, 100, "laptop", 0.9), (400, 400, 120, 30, "tv", 0.9), (500, 150, 40, 80, "cell phone", 0.9)])
    det = YoloDetector(session=FakeSession(out))
    res = det.detect(np.full((640, 640, 3), 120, np.uint8))
    assert (50, 50, 100, 70) in res and (480, 110, 40, 80) in res and len(res) == 2
