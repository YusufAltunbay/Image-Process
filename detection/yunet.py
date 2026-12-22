"""YuNet (CNN tabanlı) yüz tespiti — cv2.FaceDetectorYN.

Haar'a göre yan profil, küçük ve kısmen kapalı yüzlerde çok daha başarılıdır.
Model: models/face_detection_yunet_2023mar.onnx (scripts/download_models.py).

Varsayılan güven eşiği 0.45: WIDER Face val taramasında 0.6'ya göre recall
0.666 → 0.720 (küçük yüzler 0.550 → 0.624), precision 0.860 → 0.733.
Mahremiyet için kaçırılan yüz, yanlış alarmdan daha maliyetlidir.
Bkz. results/detection_threshold_sweep.md

YuNet yaklaşık 600 pikselden büyük yüzleri kaçırır (yakın çekim telefon fotoğrafları). Bu yüzden böyle bir
yüzün sığabileceği görüntüler küçültülüp bir kez daha aranır; ek süre ~10 ms'dir.

fine=True (fotoğraflar için): görüntü 2 kat büyütülüp uzaktaki küçük yüzler de aranır. WIDER doğrulama setinde
32 px'ten küçük yüzlerde recall 0.624 → 0.685, toplamda precision 0.733 → 0.687; süre yaklaşık 4 katıdır.
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .boxes import iou
from .paths import cv_safe_path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"

SMALL_SIDE = 640      # ikinci geçişte görüntünün uzun kenarı
BIG_FACE = 300        # ikinci geçişten yalnızca bundan büyük yüzler alınır (küçükleri tam boyutta aranır)
HUGE_FACE = 500       # bundan büyük bir yüzün içindeki küçük kutular göz/burun gibi yanlış alarmdır

FINE_SCALE = 2.0
FINE_MAX_SIDE = 3200  # büyütülmüş görüntünün uzun kenarı bunu geçmez (süre ve bellek)
FINE_MAX_FACE = 48    # büyütülmüş görüntüden yalnızca bundan küçük yüzler alınır
FINE_SCORE = 0.55     # büyütme yanlış alarmı artırır: güven eşiği en az bu


def _merge_rows(full: list, reduced: list) -> list:
    """İki geçişin satırlarını birleştirir: aynı yüzün yüksek skorlusu kalır, dev yüzün içindeki kutular atılır."""
    kept = []
    for r in sorted(full + reduced, key=lambda r: -r[14]):
        if all(iou(r[:4], k[:4]) < 0.3 for k in kept):
            kept.append(r)
    huge = [k for k in kept if min(k[2], k[3]) >= HUGE_FACE]

    def inside(r):
        return any(r[2] * r[3] < 0.25 * k[2] * k[3] and k[0] <= r[0] and k[1] <= r[1]
                   and r[0] + r[2] <= k[0] + k[2] and r[1] + r[3] <= k[1] + k[3] for k in huge)
    return [r for r in kept if not inside(r)]


class YuNetFaceDetector(Detector):
    name = "yunet"
    fine = False

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, score_threshold: float = 0.45,
                 nms_threshold: float = 0.3, top_k: int = 5000, fine: bool = False):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YuNet modeli bulunamadı: {model_path}. scripts/download_models.py çalıştırın.")
        self.net = cv2.FaceDetectorYN.create(cv_safe_path(model_path), "", (320, 320),
                                             score_threshold, nms_threshold, top_k)
        self._size = None
        self.fine = fine

    def detect_rows(self, img: np.ndarray) -> list[np.ndarray]:
        """Ham YuNet satırları: [x, y, w, h, 5 landmark (x, y), skor] (15 değer, orijinal koordinatlarda).

        Landmark'lar yüz tanıma hizalaması (FaceRecognizerSF.alignCrop) için gerekir.
        """
        if img.ndim == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img.reshape(img.shape[:2]), cv2.COLOR_GRAY2BGR)
        elif img.shape[2] > 3:
            img = np.ascontiguousarray(img[..., :3])   # BGRA -> BGR
        rows = self._detect_big_too(img)
        return self._add_small(img, rows) if self.fine else rows

    def _add_small(self, img: np.ndarray, rows: list) -> list[np.ndarray]:
        k = min(FINE_SCALE, FINE_MAX_SIDE / max(img.shape[:2]))
        if k < 1.25:
            return rows
        rows = list(rows)
        for r in sorted(self._run(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)), key=lambda r: -r[14]):
            r[:14] /= k
            if r[14] >= FINE_SCORE and max(r[2], r[3]) < FINE_MAX_FACE and all(iou(r[:4], o[:4]) < 0.3 for o in rows):
                rows.append(r)
        return rows

    def _detect_big_too(self, img: np.ndarray) -> list[np.ndarray]:
        rows = self._run(img)
        h, w = img.shape[:2]
        if min(h, w) <= 600:
            return rows
        k = max(h, w) / SMALL_SIDE
        reduced = self._run(cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA))
        for r in reduced:
            r[:14] *= k
        reduced = [r for r in reduced if min(r[2], r[3]) >= BIG_FACE]
        return _merge_rows(rows, reduced) if reduced else rows

    def _run(self, img: np.ndarray) -> list[np.ndarray]:
        h, w = img.shape[:2]
        if self._size != (w, h):  # giriş boyutu değişince ağı güncelle
            self.net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self.net.detect(img)
        return [] if faces is None else list(faces)

    @staticmethod
    def row_box(row: np.ndarray, w: int, h: int) -> Box | None:
        """Ham satırdan görüntüye kırpılmış (x, y, w, h) kutusu; geçersizse None."""
        if not np.isfinite(np.asarray(row[:4], dtype=np.float64)).all():
            return None
        x, y, bw, bh = (int(round(v)) for v in row[:4])
        # Önce köşeleri kırp, sonra boyutu köşelerden türet (x<0 iken sağ kenar kaymasın).
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        return (x1, y1, x2 - x1, y2 - y1) if x2 > x1 and y2 > y1 else None

    def detect(self, img: np.ndarray) -> list[Box]:
        h, w = img.shape[:2]
        boxes = (self.row_box(f, w, h) for f in self.detect_rows(img))
        return [b for b in boxes if b is not None]
