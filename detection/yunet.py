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

    def detect(self, img: np.ndarray) -> list[Box]:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        if self._size != (w, h):  # giriş boyutu değişince ağı güncelle
            self.net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self.net.detect(img)
        if faces is None:
            return []
        boxes = []
        for f in faces:
            x, y, bw, bh = (int(round(v)) for v in f[:4])
            # Önce köşeleri kırp, sonra boyutu köşelerden türet (x<0 iken sağ kenar kaymasın).
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes
