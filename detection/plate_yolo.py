"""Eğitilmiş YOLOv9 plaka tespitçisi (open-image-models, MIT lisansı).

Model: models/yolo-v9-t-640-license-plates-end2end.onnx
Kaynak: https://github.com/ankandrew/open-image-models (scripts/download_models.py ile indirilir).
Çalıştırıcı: onnxruntime (requirements.txt). Kurulu değilse OpenCV DNN denenir; ancak OpenCV 4.x
modelin içindeki NonMaxSuppression katmanını desteklemez, yalnızca OpenCV 5.x'te çalışır.

"end2end" model NMS'i kendi içinde yapar; çıktı satırları:
[batch, x1, y1, x2, y2, sınıf, skor] (giriş görüntüsü koordinatlarında).
Giriş, en-boy oranı korunarak (letterbox) kare boyuta getirilir; kutular geri ölçeklenir.

Model çok eğik görünen plakalarda kararsız kalıyor. tta=True iken görüntüye aynalanmış ve ±20° döndürülmüş
olarak da bakılır (4 geçiş, yaklaşık 4 kat süre); tta=False tek geçiştir (canlı kamera için).
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .paths import cv_safe_path

MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL = MODELS / "yolo-v9-t-640-license-plates-end2end.onnx"

TTA_ANGLES = (20, -20)


def _same_plate(a: Box, b: Box) -> bool:
    """İki kutudan birinin merkezi diğerinin içindeyse aynı plakadır."""
    def inside(p, q):
        return q[0] <= p[0] + p[2] / 2 <= q[0] + q[2] and q[1] <= p[1] + p[3] / 2 <= q[1] + q[3]
    return inside(a, b) or inside(b, a)


class YoloPlateDetector(Detector):
    name = "plate"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, input_size: int | None = None,
                 score_threshold: float = 0.3, tta: bool = True):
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
        self.tta = tta

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = self.size / max(h, w)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, r, dx, dy

    def _raw(self, img: np.ndarray) -> list[tuple]:
        """Tek geçiş: eşiği aşan (x1, y1, x2, y2) kutuları, img koordinatlarında (kırpılmamış)."""
        canvas, r, dx, dy = self._letterbox(img)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        if self.session is not None:
            out = self.session.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        return [((x1 - dx) / r, (y1 - dy) / r, (x2 - dx) / r, (y2 - dy) / r)
                for _, x1, y1, x2, y2, _, score in np.asarray(out).reshape(-1, 7) if score >= self.score_threshold]

    def _raw_rotated(self, img: np.ndarray, angle: float) -> list[tuple]:
        """Görüntüyü (köşeleri kesmeden) döndürüp arar; kutuları kapsayan dikdörtgen olarak geri çevirir."""
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        c, s = abs(M[0, 0]), abs(M[0, 1])
        W, H = int(h * s + w * c), int(h * c + w * s)
        M[0, 2] += (W - w) / 2
        M[1, 2] += (H - h) / 2
        inv = cv2.invertAffineTransform(M)
        out = []
        for x1, y1, x2, y2 in self._raw(cv2.warpAffine(img, M, (W, H), borderValue=(114, 114, 114))):
            pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]]) @ inv.T
            out.append((*pts.min(0), *pts.max(0)))
        return out

    def detect(self, img: np.ndarray) -> list[Box]:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        H, W = img.shape[:2]

        def clip(raw):
            out = []
            for x1, y1, x2, y2 in raw:
                x1, y1 = max(0, int(x1)), max(0, int(y1))
                x2, y2 = min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))
                if x2 > x1 and y2 > y1:
                    out.append((x1, y1, x2 - x1, y2 - y1))
            return out

        boxes = clip(self._raw(img))
        if not self.tta:
            return boxes
        found = [(W - x2, y1, W - x1, y2) for x1, y1, x2, y2 in self._raw(cv2.flip(img, 1))]
        for angle in TTA_ANGLES:
            found += self._raw_rotated(img, angle)
        # Düz geçişin bulduğu plakada onun sıkı kutusu kalır. Yalnızca ek geçişlerin bulduğu (çok eğik)
        # plakada kutular birleştirilir: tek kutu plakanın ucunu açıkta bırakabiliyor.
        extra: list[Box] = []
        for box in clip(found):
            if any(_same_plate(box, b) for b in boxes):
                continue
            for same in [b for b in extra if _same_plate(box, b)]:
                extra.remove(same)
                x, y = min(box[0], same[0]), min(box[1], same[1])
                box = (x, y, max(box[0] + box[2], same[0] + same[2]) - x, max(box[1] + box[3], same[1] + same[3]) - y)
            extra.append(box)
        return boxes + extra
