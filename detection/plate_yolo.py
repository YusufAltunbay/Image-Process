"""Eğitilmiş YOLOv9 plaka tespitçisi (open-image-models, MIT lisansı).

Model: models/yolo-v9-t-640-license-plates-end2end.onnx
Kaynak: https://github.com/ankandrew/open-image-models (scripts/download_models.py ile indirilir).
Çalıştırıcı: onnxruntime (requirements.txt). Kurulu değilse OpenCV DNN denenir; ancak OpenCV 4.x
modelin içindeki NonMaxSuppression katmanını desteklemez, yalnızca OpenCV 5.x'te çalışır.

"end2end" model NMS'i kendi içinde yapar; çıktı satırları:
[batch, x1, y1, x2, y2, sınıf, skor] (giriş görüntüsü koordinatlarında).
Giriş, en-boy oranı korunarak (letterbox) kare boyuta getirilir; kutular geri ölçeklenir.
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .paths import cv_safe_path

MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL = MODELS / "yolo-v9-t-640-license-plates-end2end.onnx"


class YoloPlateDetector(Detector):
    name = "plate"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, input_size: int | None = None,
                 score_threshold: float = 0.3):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Plaka modeli bulunamadı: {model_path}. scripts/download_models.py çalıştırın.")
        if input_size is None:  # dosya adından: ...-t-640-...
            parts = [p for p in model_path.stem.split("-") if p.isdigit()]
            input_size = int(parts[0]) if parts else 640
        self.session, self.net = None, None
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
        except ImportError:
            try:
                self.net = cv2.dnn.readNet(cv_safe_path(model_path))
            except cv2.error as e:
                raise RuntimeError("Plaka modeli için onnxruntime gerekli (pip install onnxruntime); "
                                   f"OpenCV {cv2.__version__} bu modeli yükleyemiyor.") from e
        self.size = input_size
        self.score_threshold = score_threshold

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = self.size / max(h, w)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, r, dx, dy

    def detect(self, img: np.ndarray) -> list[Box]:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        H, W = img.shape[:2]
        canvas, r, dx, dy = self._letterbox(img)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        if self.session is not None:
            out = self.session.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        out = np.asarray(out).reshape(-1, 7)
        boxes = []
        for _, x1, y1, x2, y2, _, score in out:
            if score < self.score_threshold:
                continue
            x1, x2 = (np.array([x1, x2]) - dx) / r
            y1, y2 = (np.array([y1, y2]) - dy) / r
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes
