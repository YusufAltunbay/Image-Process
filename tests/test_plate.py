import cv2
import numpy as np
import pytest

from detection import get_detector
from detection.boxes import iou
from detection.paths import read_image
from detection.plate import CombinedDetector, PlateDetector


def draw_plate(img, x, y, w, text="34 ABC 123"):
    """Beyaz zemin, siyah çerçeve ve karakterlerle sentetik plaka çizer; gerçek kutuyu döner."""
    h = int(w / 4.7)
    cv2.rectangle(img, (x, y), (x + w, y + h), (240, 240, 240), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 20, 20), max(1, h // 20))
    cv2.rectangle(img, (x, y), (x + w // 12, y + h), (160, 60, 0), -1)  # TR mavi şerit
    scale = h / 32
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(scale * 2)))
    room = 0.85 * (w - w // 12)
    if tw > room:  # yazı plakaya sığmalı (aksi halde dışarı taşar)
        scale *= room / tw
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(scale * 2)))
    cv2.putText(img, text, (x + w // 12 + (w - w // 12 - tw) // 2, y + (h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), max(1, int(scale * 2.2)), cv2.LINE_AA)
    return (x, y, w, h)


def scene(width=1024, height=640, seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(40, 120, (8, 12, 3), dtype=np.uint8), (width, height), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(img, (200, 250), (820, 520), (90, 30, 30), -1)  # araç gövdesi
    return img


@pytest.mark.parametrize("pw", [160, 240, 360])
def test_detects_synthetic_plate(pw):
    img = scene()
    gt = draw_plate(img, 512 - pw // 2, 400, pw)
    boxes = PlateDetector().detect(img)
    assert any(iou(b, gt) > 0.4 for b in boxes), (gt, boxes)


def test_no_plate_on_plain_scene():
    assert PlateDetector().detect(scene()) == []


def test_two_plates():
    img = scene(1280, 720)
    g1 = draw_plate(img, 150, 450, 220)
    g2 = draw_plate(img, 850, 500, 200, "06 KL 4521")
    boxes = PlateDetector().detect(img)
    assert all(any(iou(b, g) > 0.4 for b in boxes) for g in (g1, g2)), boxes


def test_combined_and_factory():
    img = scene()
    draw_plate(img, 400, 400, 240)
    det = get_detector("plate-classic")
    assert det.detect(img)
    comb = CombinedDetector(det, det)
    assert len(comb.detect(img)) == 2 * len(det.detect(img))
    assert comb.name == "plate+plate"


def test_face_and_plate_together():
    """Gerçek yüz (lena) + sentetik plaka: birleşik tespitçi ikisini de bulur."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / "face_detection_yunet_2023mar.onnx").exists():
        pytest.skip("YuNet modeli yok")
    img = cv2.copyMakeBorder(read_image(str(root / "data" / "lena.jpg")), 0, 200, 0, 300, cv2.BORDER_CONSTANT,
                             value=(70, 70, 70))
    gt = draw_plate(img, 520, 560, 260)
    boxes = get_detector("yunet+plate-classic").detect(img)
    assert any(iou(b, gt) > 0.4 for b in boxes)
    assert any(200 < b[0] + b[2] / 2 < 360 and 180 < b[1] + b[3] / 2 < 400 for b in boxes)  # yüz


@pytest.mark.parametrize("name", ["Turkisches_Autokennzeichen_von_Erzurum_.jpg", "Fiat_Palio_in_Pendik_2026.jpg",
                                  "1962_Impala_in_Turkish_wedding.jpg"])
def test_real_plates(name):
    """Gerçek fotoğraflar (Wikimedia Commons): yakın çekim, eğik ve iki satırlı plaka."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "data" / "plates"
    img = read_image(str(root / name))
    gt = tuple(json.loads((root / "labels.json").read_text(encoding="utf-8"))[name][0])
    boxes = PlateDetector().detect(img)
    cx, cy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    assert any(b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3] for b in boxes), boxes


@pytest.mark.parametrize("name", ["Turkisches_Autokennzeichen_von_Erzurum_.jpg", "Fiat_Palio_in_Pendik_2026.jpg",
                                  "1962_Impala_in_Turkish_wedding.jpg", "Skoda_Kodiaq_in_Pendik.jpg",
                                  "Citroen_C5_blue_Pendik.jpg", "Mercedes_Benz_MB800_TR_.jpg", "Dolmus_in_Kusadas.jpg"])
def test_yolo_finds_real_plates(name):
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / "yolo-v9-t-640-license-plates-end2end.onnx").exists():
        pytest.skip("YOLO plaka modeli yok")
    img = read_image(str(root / "data" / "plates" / name))
    gt = json.loads((root / "data" / "plates" / "labels.json").read_text(encoding="utf-8"))[name][0]
    cx, cy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    boxes = get_detector("plate").detect(img)
    assert any(b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3] for b in boxes), boxes
    assert get_detector("plate").name == "plate"


def test_yolo_no_plate_on_face_photo():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / "yolo-v9-t-640-license-plates-end2end.onnx").exists():
        pytest.skip("YOLO plaka modeli yok")
    assert get_detector("plate").detect(read_image(str(root / "data" / "lena.jpg"))) == []


@pytest.mark.parametrize("name,shear", [("Turkisches_Autokennzeichen_von_Erzurum_.jpg", -0.6),
                                        ("Mercedes_Benz_MB800_TR_.jpg", 0.6), ("Fiat_Palio_in_Pendik_2026.jpg", -0.7)])
def test_yolo_tilted_plate_needs_extra_passes(name, shear):
    """Çok eğik plaka: tek geçiş (plate-fast) kaçırır, aynalı/döndürülmüş geçişler (plate) bulur."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / "yolo-v9-t-640-license-plates-end2end.onnx").exists():
        pytest.skip("YOLO plaka modeli yok")
    img = read_image(str(root / "data" / "plates" / name))
    x, y, w, h = json.loads((root / "data" / "plates" / "labels.json").read_text(encoding="utf-8"))[name][0]
    H, W = img.shape[:2]
    M = np.array([[1, 0, 0], [shear, 1, max(0, -shear * W)]], float)
    img = cv2.warpAffine(img, M, (W, int(H + abs(shear) * W)), borderValue=(114, 114, 114))
    cx, cy = M @ [x + w / 2, y + h / 2, 1]

    def hit(det):
        return any(b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3] for b in get_detector(det).detect(img))
    assert not hit("plate-fast") and hit("plate")


def test_yolo_extra_passes_keep_tight_box():
    """Düz geçişin bulduğu plakada ek geçişler kutuyu büyütmez veya çoğaltmaz."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / "yolo-v9-t-640-license-plates-end2end.onnx").exists():
        pytest.skip("YOLO plaka modeli yok")
    img = read_image(str(root / "data" / "plates" / "Fiat_Palio_in_Pendik_2026.jpg"))
    fast = get_detector("plate-fast").detect(img)
    assert fast and get_detector("plate").detect(img)[:len(fast)] == fast
