"""YOLO tespitçisi: ağırlık gerektirmeyen testler (sahte onnxruntime oturumu)."""
import numpy as np
import pytest

from detection import get_detector
from detection.plate import CombinedDetector
from detection.yolo import COCO_IDS, KEYBOARD_ID, YoloDetector, decode, letterbox, screen_model

NC = 80


def raw_output(dets, n=8400):
    """dets: (cx, cy, w, h, sınıf_adı, skor) listesi -> (1, 84, n) YOLOv8 çıktısı."""
    out = np.zeros((1, 4 + NC, n), np.float32)
    for i, (cx, cy, w, h, cls, sc) in enumerate(dets):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + COCO_IDS[cls], i] = sc
    return out


class FakeSession:
    def __init__(self, out, features=None):
        self.out, self.last, self.features = out, None, features or {}

    def get_inputs(self):
        return [type("I", (), {"name": "images", "shape": [1, 3, 640, 640]})()]

    def get_outputs(self):
        return [type("O", (), {"name": n})() for n in ("output0", *self.features)]

    def run(self, names, feed):
        self.last = feed["images"]
        return [self.out, *(self.features[n] for n in names[1:])]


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
    assert cb[0].disabled == (screen_model() is None)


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
    if screen_model():
        pytest.skip("model mevcut")
    r = subprocess.run([sys.executable, "run_video.py", "--source", str(root / "data" / "test_pan.mp4"), "--screens",
                        "--output", str(tmp_path / "o.mp4")], cwd=root, capture_output=True, text=True,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
    assert r.returncode == 2 and "export_yolo" in r.stderr and "Traceback" not in r.stderr


# ------------------------------------------------------------ yalnızca ekran bölgesi
from detection.screen import find_screen, hinge_fraction, is_screen_like  # noqa: E402


def test_find_screen_uses_class_and_shape_rules():
    img = np.full((400, 600, 3), 120, np.uint8)
    assert find_screen(img, (0, 0, 300, 200), "laptop") == (0, 0, 300, 160)      # menteşe bulunamazsa: üst %80
    assert find_screen(img, (0, 0, 300, 200), "tv") == (0, 0, 300, 180)          # monitör: üst %90
    assert find_screen(img, (10, 10, 100, 180), "cell phone") == (10, 10, 100, 180)
    # dikey 'laptop'/'tv' kutusu tablet/telefondur: tamamı
    assert find_screen(img, (10, 10, 150, 200), "laptop") == (10, 10, 150, 200)
    assert find_screen(img, (10, 10, 150, 200), "tv") == (10, 10, 150, 200)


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
    # (1) klavyesi görünmeyen laptop: tamamı; (2) yassı 'tv' kutusu (ayak): atılır; (3) telefon: tamamı
    out = raw_output([(cx, cy, 100, 100, "laptop", 0.9), (400, 400, 120, 30, "tv", 0.9), (500, 150, 40, 80, "cell phone", 0.9)])
    det = YoloDetector(session=FakeSession(out))
    res = det.detect(np.full((640, 640, 3), 120, np.uint8))
    assert (50, 50, 100, 100) in res and (480, 110, 40, 80) in res and len(res) == 2


def _laptop(screen_frac, h=200, w=300, seed=1):
    """Gürültülü arka plan değil: ekran (parlak içerik + koyu çerçeve) üstte, anahtar ızgaralı klavye altta."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 150, np.uint8)
    sb = int(h * screen_frac)
    img[:sb] = 25                                       # çerçeve
    img[8:sb - 8, 10:w - 10] = (200, 170, 90)           # ekran camı
    img[12:sb - 12:14, 14:w - 14] = (120, 90, 40)       # ekran içeriğinden satırlar
    img[sb:h - 6] = (70, 70, 70)                        # klavye tabanı
    for r in range(sb + 12, h - 14, 16):                # anahtar ızgarası
        for cx in range(14, w - 20, 18):
            img[r:r + 10, cx:cx + 14] = rng.integers(20, 60)
    return img


@pytest.mark.parametrize("screen_frac", [0.55, 0.65, 0.75])
def test_hinge_fraction_finds_screen_bottom_and_keeps_screen(screen_frac):
    img = _laptop(screen_frac)
    import cv2
    f = hinge_fraction(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert f is not None
    assert f >= screen_frac - 0.02          # ekran kaçmaz (en önemli ölçüt)
    assert f <= screen_frac + 0.12          # klavye büyük ölçüde dışarıda


def test_hinge_fraction_none_on_flat_or_tiny():
    assert hinge_fraction(np.full((200, 300), 120, np.uint8)) is None
    assert hinge_fraction(np.full((20, 20), 120, np.uint8)) is None


def test_find_screen_uses_hinge_for_landscape_laptop_only():
    img = _laptop(0.6)
    x, y, w, h = find_screen(img, (0, 0, 300, 200), "laptop")
    assert 0.58 * 200 <= h <= 0.72 * 200
    assert find_screen(img, (0, 0, 300, 200), "tv") == (0, 0, 300, 180)  # monitör: sabit oran


def test_portrait_laptop_with_hinge_is_cut_but_portrait_tablet_is_whole():
    laptop = _laptop(0.5, h=300, w=200)               # yukarıdan çekilmiş dizüstü: dikey kutu
    x, y, w, h = find_screen(laptop, (0, 0, 200, 300), "laptop")
    assert 0.48 * 300 <= h <= 0.7 * 300                # ekran kapsanır, klavye büyük ölçüde dışarıda
    grad = np.tile(np.linspace(60, 200, 300, dtype=np.uint8)[:, None, None], (1, 200, 3))  # düz tablet ekranı
    assert find_screen(grad, (0, 0, 200, 300), "laptop") == (0, 0, 200, 300)
    assert find_screen(grad, (0, 0, 200, 300), "tv") == (0, 0, 200, 300)


# ------------------------------------------------------------ klavyeye göre ekranın altı
def test_laptop_is_cut_only_when_keyboard_shows_it_from_the_front():
    img, box = np.full((400, 600, 3), 120, np.uint8), (100, 100, 200, 200)
    cut = lambda *kb: find_screen(img, box, "laptop", list(kb))[3]  # noqa: E731
    assert cut() == 200                                    # klavye görünmüyor: tamamı kapanır
    assert cut((110, 210, 180, 70)) == round(200 * (0.55 + 0.04))
    assert cut((110, 210, 90, 70)) == 200                  # dar klavye: dizüstü yandan
    assert cut((180, 210, 120, 70)) == 200                 # klavye yana kaymış
    assert cut((110, 120, 180, 150)) == 200                # klavye üstte: ters ya da tepeden
    assert cut((110, 290, 180, 90)) == 200                 # başka bir klavye


def test_edge_search_cannot_cut_above_keyboard(monkeypatch):
    import detection.screen as sc
    img, box, kb = np.full((400, 600, 3), 120, np.uint8), (0, 0, 200, 200), [(10, 120, 180, 60)]
    for hinge, expected in ((0.35, 0.64), (0.68, 0.68), (0.9, 0.72), (None, 0.64)):
        monkeypatch.setattr(sc, "hinge_fraction", lambda g, h=hinge: h)
        assert find_screen(img, box, "laptop", kb)[3] == round(200 * expected)


def test_detector_passes_keyboards_and_does_not_report_them():
    img = np.full((640, 640, 3), 120, np.uint8)
    out = raw_output([(200, 200, 200, 200, "laptop", 0.9), (200, 250, 180, 60, "tv", 0.0), (500, 500, 90, 40, "tv", 0.0)])
    out[0, 4 + KEYBOARD_ID, 1:3] = 0.3
    assert YoloDetector(session=FakeSession(out)).detect(img) == [(100, 100, 200, round(200 * (0.6 + 0.04)))]


def test_flexible_model_gets_unpadded_input_and_boxes_map_back():
    sess = FakeSession(raw_output([(480, 256, 96, 64, "tv", 0.9)]))
    sess.get_inputs = lambda: [type("I", (), {"name": "images", "shape": ["batch", 3, "height", "width"]})()]
    det = YoloDetector(session=sess, screen_only=False)
    assert det.detect(np.zeros((500, 1000, 3), np.uint8)) == [(450, 233, 100, 67)]
    assert sess.last.shape == (1, 3, 480, 960)
    assert get_detector("screen-fast", session=sess).imgsz == 640


def test_old_small_model_is_used_when_new_one_is_missing(monkeypatch, tmp_path):
    import detection.yolo as y
    monkeypatch.setattr(y, "DEFAULT_MODEL", tmp_path / "s.onnx")
    monkeypatch.setattr(y, "OLD_MODEL", tmp_path / "n.onnx")
    assert y.screen_model() is None
    (tmp_path / "n.onnx").touch()
    assert y.screen_model().name == "n.onnx"
    (tmp_path / "s.onnx").touch()
    assert y.screen_model().name == "s.onnx"


# ------------------------------------------------------------ açık / kapalı ekran
def _state_session(dets):
    maps = {"feat16": np.zeros((1, 256, 40, 40), np.float32), "feat32": np.zeros((1, 512, 20, 20), np.float32)}
    return FakeSession(raw_output(dets), maps)


def test_off_and_turned_away_screens_are_skipped(monkeypatch):
    import detection.yolo as y
    seen = []
    monkeypatch.setattr(y, "on_probability", lambda f, box: seen.append(tuple(round(v) for v in box)) or (0.1 if box[0] < 300 else 0.9))
    sess = _state_session([(100, 200, 80, 60, "cell phone", 0.9), (500, 200, 80, 60, "cell phone", 0.9)])
    img = np.full((320, 640, 3), 120, np.uint8)
    det = YoloDetector(session=sess)
    assert det.tells_on_from_off and det.detect(img) == [(460, 10, 80, 60)]
    assert (60, 170, 80, 60) in seen                       # kutu model girişi koordinatlarında verilir (üst boşluk 160)
    assert len(YoloDetector(session=sess, screen_only=False).detect(img)) == 2


def test_everything_is_censored_when_model_cannot_tell(monkeypatch):
    import detection.yolo as y
    monkeypatch.setattr(y, "on_probability", lambda *a: 0.0)
    det = YoloDetector(session=FakeSession(raw_output([(100, 200, 80, 60, "cell phone", 0.9)])))
    assert not det.tells_on_from_off and len(det.detect(np.full((640, 640, 3), 120, np.uint8))) == 1


def test_describe_reads_the_box_and_its_center():
    from detection.screen_state import describe
    a, b = np.zeros((2, 40, 40), np.float32), np.zeros((3, 20, 20), np.float32)
    a[0, 10:20, 10:20] = 1                                 # kutu: 160..320 px
    a[1, 19, 19] = 5                                       # yalnızca köşede: ortada görünmez
    d = describe((a, b), (160, 160, 160, 160))
    assert d.shape == (2 * 2 * (2 + 3),)
    assert d[0] == 1 and d[3] == 5 and d[4] == 1 and d[7] == 0


def test_small_devices_are_treated_as_on_and_edges_do_not_crash():
    from detection.screen_state import on_probability
    maps = (np.zeros((256, 40, 40), np.float32), np.zeros((512, 20, 20), np.float32))
    assert on_probability(maps, (10, 10, 30, 20)) == 1.0
    for box in ((-20, -20, 60, 60), (630, 630, 60, 60), (0, 0, 640, 640), (100, 100, 41, 1)):
        assert 0 <= on_probability(maps, box) <= 1


def test_real_model_tells_lit_screen_from_the_same_dark_screen():
    det = YoloDetector() if screen_model() else None
    if det is None or not det.tells_on_from_off:
        pytest.skip("ekran modeli yok ya da eski")

    def monitor(lit):
        import cv2
        img = np.full((480, 640, 3), (150, 165, 175), np.uint8)
        cv2.rectangle(img, (0, 400), (640, 480), (70, 100, 130), -1)
        cv2.rectangle(img, (290, 330), (350, 400), (40, 40, 40), -1)
        cv2.rectangle(img, (230, 392), (410, 406), (40, 40, 40), -1)
        cv2.rectangle(img, (140, 90), (500, 330), (25, 25, 25), -1)
        cv2.rectangle(img, (152, 102), (488, 312), (250, 245, 240) if lit else (14, 14, 14), -1)
        if lit:
            cv2.rectangle(img, (152, 102), (488, 124), (200, 120, 40), -1)
            for y in range(140, 300, 14):
                cv2.line(img, (170, y), (300 + (y * 37) % 160, y), (60, 60, 60), 3)
        return img

    def is_on(img):                                        # çizimi model bulmayabilir: karar doğrudan sorulur
        _, features, scale, pad = det.forward(img)
        return det._is_on(features, (140, 90, 360, 316), scale, pad)
    assert is_on(monitor(True)) and not is_on(monitor(False))
