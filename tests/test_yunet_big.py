"""YuNet'in büyük yüz geçişi: yakın çekim telefon fotoğraflarında yüz açıkta kalmasın."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from detection.boxes import iou
from detection.identity import FaceMatcher
from detection.yunet import DEFAULT_MODEL, YuNetFaceDetector, _merge_rows

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="YuNet modeli yok")


@pytest.mark.parametrize("size", [1024, 2000, 3000, 4000])
def test_big_face_found_at_phone_resolution(size):
    img = cv2.imread(str(ROOT / "data" / "lena.jpg"))[120:420, 130:430]      # yüz karenin çoğunu kaplar
    det = YuNetFaceDetector()
    small = det.detect(img)[0]
    k = size / img.shape[0]
    boxes = det.detect(cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC))
    assert any(iou(b, tuple(v * k for v in small)) > 0.5 for b in boxes)


def test_big_reference_photo_is_accepted():
    img = cv2.resize(cv2.imread(str(ROOT / "data" / "lena.jpg"))[120:420, 130:430], (3000, 3000))
    m = FaceMatcher(YuNetFaceDetector())
    _, area = m.add_reference(img)
    assert area > 1000 ** 2                                # yanlış alarm değil, asıl yüz alındı


def test_small_images_are_searched_once(monkeypatch):
    det, calls = YuNetFaceDetector(), []
    run = det._run
    monkeypatch.setattr(det, "_run", lambda img: calls.append(img.shape) or run(img))
    det.detect(np.zeros((540, 960, 3), np.uint8))          # canlı kamera boyutu: ek süre yok
    assert len(calls) == 1
    det.detect(np.zeros((1080, 1920, 3), np.uint8))
    assert len(calls) == 3 and max(calls[-1][:2]) == 640


def _row(x, y, w, h, score):
    return np.array([x, y, w, h, *[0] * 10, score], np.float32)


def test_merge_keeps_best_duplicate_and_drops_only_boxes_inside_huge_face():
    big, dup = _row(100, 100, 800, 900, 0.9), _row(120, 110, 780, 880, 0.6)
    nose, neighbour, edge = _row(400, 400, 90, 90, 0.8), _row(1000, 100, 90, 90, 0.5), _row(850, 100, 120, 120, 0.5)
    kept = _merge_rows([dup, nose, neighbour, edge], [big])
    assert [r[0] for r in kept] == [100, 1000, 850]        # kenardan taşan kutu başka yüz olabilir: kalır
    mid = _row(0, 0, 400, 400, 0.9)
    assert len(_merge_rows([_row(100, 100, 90, 90, 0.8)], [mid])) == 2


# ---- küçük yüzler (fine)
def _crowd(face=16):
    """Gri zeminde küçültülmüş gerçek yüzler; (görüntü, yüzlerin yaklaşık yerleri)."""
    lena = cv2.imread(str(ROOT / "data" / "lena.jpg"))[150:400, 170:380]
    small = cv2.resize(lena, (round(face * 1.4), round(face * 1.4 * 250 / 210)), interpolation=cv2.INTER_AREA)
    img, spots = np.full((480, 640, 3), 128, np.uint8), []
    for y in range(40, 440, 100):
        for x in range(40, 600, 100):
            img[y:y + small.shape[0], x:x + small.shape[1]] = small
            spots.append((x, y, small.shape[1], small.shape[0]))
    return img, spots


def _hits(boxes, spots):
    return sum(any(iou(b, s) > 0.2 for b in boxes) for s in spots)


def test_fine_finds_more_small_faces_and_keeps_the_others():
    from detection import get_detector
    img, spots = _crowd()
    plain, fine = get_detector("yunet").detect(img), get_detector("yunet-fine").detect(img)
    assert _hits(fine, spots) > _hits(plain, spots)
    assert set(plain) <= set(fine)                                           # ilk aramanın kutuları değişmez
    assert not any(iou(a, b) >= 0.3 for i, a in enumerate(fine) for b in fine[:i] if a not in plain)


def test_fine_does_not_enlarge_big_photos(monkeypatch):
    det, sizes = YuNetFaceDetector(fine=True), []
    monkeypatch.setattr(det, "_run", lambda img: sizes.append(max(img.shape[:2])) or [])
    det.detect(np.zeros((400, 1000, 3), np.uint8))
    det.detect(np.zeros((400, 2000, 3), np.uint8))
    det.detect(np.zeros((400, 3000, 3), np.uint8))
    assert sizes == [1000, 2000, 2000, 3200, 3000]
