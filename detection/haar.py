"""Haar Cascade (Viola-Jones) ile klasik yüz tespiti.

Not: OpenCV 5.x CascadeClassifier'ı kaldırdı. Bu sınıf OpenCV 4.x ile çalışır;
5.x'te anlaşılır bir hata verir. XML dosyası: models/haarcascade_frontalface_default.xml
(scripts/download_models.py ile indirilebilir).
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .paths import cv_safe_path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "haarcascade_frontalface_default.xml"


class HaarFaceDetector(Detector):
    name = "haar"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, scale_factor: float = 1.1,
                 min_neighbors: int = 5, min_size: tuple[int, int] = (24, 24)):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                f"Bu OpenCV sürümünde ({cv2.__version__}) CascadeClassifier yok. "
                "Haar için 'pip install \"opencv-python<5\"' kullanın veya YuNet tespitçisini seçin.")
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Haar modeli bulunamadı: {model_path}. scripts/download_models.py çalıştırın.")
        self.cascade = cv2.CascadeClassifier(cv_safe_path(model_path))
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, img: np.ndarray) -> list[Box]:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # aydınlatma farklarına karşı
        faces = self.cascade.detectMultiScale(gray, scaleFactor=self.scale_factor,
                                              minNeighbors=self.min_neighbors, minSize=self.min_size)
        return [tuple(int(v) for v in f) for f in faces]
