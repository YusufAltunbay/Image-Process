"""YuNet (CNN tabanlı) yüz tespiti — cv2.FaceDetectorYN.

Haar'a göre yan profil, küçük ve kısmen kapalı yüzlerde çok daha başarılıdır.
Model: models/face_detection_yunet_2023mar.onnx (scripts/download_models.py).

Varsayılan güven eşiği 0.45: WIDER Face val taramasında 0.6'ya göre recall
0.666 → 0.719 (küçük yüzler 0.550 → 0.624), precision 0.860 → 0.732.
Mahremiyet için kaçırılan yüz, yanlış alarmdan daha maliyetlidir.
Bkz. results/detection_threshold_sweep.md
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .paths import cv_safe_path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


class YuNetFaceDetector(Detector):
    name = "yunet"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, score_threshold: float = 0.45,
                 nms_threshold: float = 0.3, top_k: int = 5000):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YuNet modeli bulunamadı: {model_path}. scripts/download_models.py çalıştırın.")
        self.net = cv2.FaceDetectorYN.create(cv_safe_path(model_path), "", (320, 320),
                                             score_threshold, nms_threshold, top_k)
        self._size = None

    def detect_rows(self, img: np.ndarray) -> list[np.ndarray]:
        """Ham YuNet satırları: [x, y, w, h, 5 landmark (x, y), skor] (15 değer, orijinal koordinatlarda).

        Landmark'lar yüz tanıma hizalaması (FaceRecognizerSF.alignCrop) için gerekir.
        """
        if img.ndim == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img.reshape(img.shape[:2]), cv2.COLOR_GRAY2BGR)
        elif img.shape[2] > 3:
            img = np.ascontiguousarray(img[..., :3])   # BGRA -> BGR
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
