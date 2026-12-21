"""YOLO (COCO) ile nesne tespiti — açık bilgisayar / ekran sansürü için.

COCO sınıflarından `laptop`, `tv` (masaüstü monitörler bu sınıfa girer) ve istenirse
`cell phone` bulunur. Model ONNX olarak `onnxruntime` ile çalışır; ultralytics gerekmez.
Model dosyası: models/yolov8n.onnx  (scripts/export_yolo.py ile üretilir).

COCO sınıfı "laptop" kapalı dizüstüleri de bulur; ekranın açık olup olmadığını ayırt etmez.
Mahremiyet için kapalıyı da sansürlemek, açığı kaçırmaktan daha ucuzdur.
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .paths import cv_safe_path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "yolov8n.onnx"

# COCO-80 sınıf numaraları
COCO_IDS = {"tv": 62, "laptop": 63, "cell phone": 67}
SCREEN_CLASSES = ("laptop", "tv")


def letterbox(img: np.ndarray, size: int = 640):
    """En-boy oranını koruyarak size×size'a sığdırır. (görüntü, ölçek, (pad_x, pad_y)) döner."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, (px, py)


def decode(output: np.ndarray, scale: float, pad: tuple[int, int], shape: tuple[int, int],
           class_ids: tuple[int, ...], score_threshold: float = 0.35, nms_threshold: float = 0.45) -> list[Box]:
    """YOLOv8 ham çıktısını (1, 4+nc, N) ya da (1, N, 4+nc) orijinal görüntü kutularına çevirir."""
    out = np.asarray(output)
    out = out[0] if out.ndim == 3 else out
    if out.shape[0] < out.shape[1]:  # (4+nc, N) -> (N, 4+nc)
        out = out.T
    if out.shape[1] <= 4 or not class_ids:
        return []
    scores = out[:, 4:][:, list(class_ids)]
    best = scores.max(axis=1)
    ok = np.isfinite(best) & np.isfinite(out[:, :4]).all(axis=1)  # bozuk model çıktısı kutuyu düşürür, çökertmez
    keep = np.flatnonzero(ok & (best >= score_threshold))
    if keep.size == 0:
        return []
    h, w = shape
    cx, cy, bw, bh = (out[keep, i] for i in range(4))
    x1 = (cx - bw / 2 - pad[0]) / scale
    y1 = (cy - bh / 2 - pad[1]) / scale
    x2 = (cx + bw / 2 - pad[0]) / scale
    y2 = (cy + bh / 2 - pad[1]) / scale
    x1, y1 = np.clip(x1, 0, w), np.clip(y1, 0, h)
    x2, y2 = np.clip(x2, 0, w), np.clip(y2, 0, h)
    rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(rects.tolist(), best[keep].astype(float).tolist(), score_threshold, nms_threshold)
    boxes = []
    for i in np.asarray(idx).reshape(-1):
        x, y, ww, hh = rects[i]
        xi, yi = int(np.floor(x)), int(np.floor(y))
        xe, ye = int(np.ceil(x + ww)), int(np.ceil(y + hh))
        if xe > xi and ye > yi:
            boxes.append((xi, yi, xe - xi, ye - yi))
    return boxes


def _as_uint8(img: np.ndarray) -> np.ndarray:
    """Modelin beklediği 0-255 uint8'e çevirir (uint16 → 8 bit, float [0,1] → ×255)."""
    if img.dtype == np.uint8:
        return img
    a = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if img.dtype == np.uint16:
        a = a / 257.0
    elif np.issubdtype(img.dtype, np.floating) and a.max(initial=0.0) <= 1.0:
        a = a * 255.0
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


class YoloDetector(Detector):
    name = "screen"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, classes=SCREEN_CLASSES,
                 score_threshold: float = 0.35, nms_threshold: float = 0.45, imgsz: int = 640, session=None):
        unknown = [c for c in classes if c not in COCO_IDS]
        if unknown:
            raise ValueError(f"Desteklenmeyen sınıf: {unknown}. Seçenekler: {sorted(COCO_IDS)}")
        self.class_ids = tuple(COCO_IDS[c] for c in classes)
        self.score_threshold, self.nms_threshold, self.imgsz = score_threshold, nms_threshold, imgsz
        if session is None:
            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"YOLO modeli bulunamadı: {model_path}. scripts/export_yolo.py çalıştırın.")
            import onnxruntime as ort
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.session = session
        self._input = session.get_inputs()[0].name

    def detect(self, img: np.ndarray) -> list[Box]:
        if img.size == 0:
            return []
        img = _as_uint8(img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        canvas, scale, pad = letterbox(img[..., :3], self.imgsz)
        blob = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self._input: np.ascontiguousarray(blob)})[0]
        return decode(out, scale, pad, img.shape[:2], self.class_ids, self.score_threshold, self.nms_threshold)
