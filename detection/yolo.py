"""YOLO (COCO) ile nesne tespiti — açık bilgisayar / ekran sansürü için.

COCO sınıflarından `laptop`, `tv` (masaüstü monitörler bu sınıfa girer) ve `cell phone` (telefon,
çoğu tablet) bulunur. Cihaz kutusunun içinde yalnızca ekran bölgesi döndürülür (`screen_only=True`,
bkz. detection/screen.py); taban, klavye ve monitör ayağı sansürlenmez.
Güven eşiği 0.25: karanlıkta duran telefon gibi sınırda skorlu ekranlar kaçmasın (kaçırmak daha pahalı). Model ONNX olarak `onnxruntime` ile çalışır; ultralytics gerekmez.
Model dosyası: models/yolov8s.onnx  (scripts/export_yolo.py ile üretilir). Yoksa eski, küçük yolov8n.onnx kullanılır.
Fotoğraf ve videoda 960, canlı kamerada 640 piksellik girişle çalışır (bkz. results/screen_eval.md).

Model kapalı ekranı ve arkası dönük cihazı da bulur; bunlar `screen_only=True` iken ayıklanır
(detection/screen_state.py). Eski modelde gereken iç çıktılar yoksa hepsi sansürlenir.
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .ort import make_session
from .paths import cv_safe_path
from .screen import find_screen, is_screen_like
from .screen_state import FEATURES, THRESHOLD as ON_THRESHOLD, WEIGHTS, on_probability

MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL, OLD_MODEL = MODELS / "yolov8s.onnx", MODELS / "yolov8n.onnx"

# COCO-80 sınıf numaraları
COCO_IDS = {"tv": 62, "laptop": 63, "cell phone": 67}
SCREEN_CLASSES = ("laptop", "tv", "cell phone")
KEYBOARD_ID = 66
KEYBOARD_THRESHOLD = 0.1  # düşük: yalnızca dizüstünün ekranı nerede bitiyor diye bakılır


def screen_model() -> Path | None:
    """Kullanılacak ekran modeli; hiçbiri yoksa None."""
    return next((m for m in (DEFAULT_MODEL, OLD_MODEL) if m.exists()), None)


def letterbox(img: np.ndarray, size: int = 640, square: bool = True):
    """En-boy oranını koruyarak size×size'a sığdırır. (görüntü, ölçek, (pad_x, pad_y)) döner.

    square=False: boş kenar yalnızca 32'nin katına tamamlanır, model boşa çalışmaz."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    cw, ch = (size, size) if square else (-(-nw // 32) * 32, -(-nh // 32) * 32)
    px, py = (cw - nw) // 2, (ch - nh) // 2
    canvas = np.full((ch, cw, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, (px, py)


def decode(output: np.ndarray, scale: float, pad: tuple[int, int], shape: tuple[int, int],
           class_ids: tuple[int, ...], score_threshold: float = 0.35, nms_threshold: float = 0.45,
           return_classes: bool = False) -> list:
    """YOLOv8 ham çıktısını (1, 4+nc, N) ya da (1, N, 4+nc) orijinal görüntü kutularına çevirir.

    return_classes=True iken her eleman (kutu, sınıf_no) olur."""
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
    cls_of = np.asarray(class_ids)[scores[keep].argmax(axis=1)]
    for i in np.asarray(idx).reshape(-1):
        x, y, ww, hh = rects[i]
        xi, yi = int(np.floor(x)), int(np.floor(y))
        xe, ye = int(np.ceil(x + ww)), int(np.ceil(y + hh))
        if xe > xi and ye > yi:
            box = (xi, yi, xe - xi, ye - yi)
            boxes.append((box, int(cls_of[i])) if return_classes else box)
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

    def __init__(self, model_path: str | Path | None = None, classes=SCREEN_CLASSES,
                 score_threshold: float = 0.25, nms_threshold: float = 0.45, imgsz: int = 960, session=None,
                 screen_only: bool = True):
        unknown = [c for c in classes if c not in COCO_IDS]
        if unknown:
            raise ValueError(f"Desteklenmeyen sınıf: {unknown}. Seçenekler: {sorted(COCO_IDS)}")
        self.class_ids = tuple(COCO_IDS[c] for c in classes)
        self.score_threshold, self.nms_threshold = score_threshold, nms_threshold
        self.screen_only = screen_only
        if session is None:
            model_path = Path(model_path or screen_model() or DEFAULT_MODEL)
            if not model_path.exists():
                raise FileNotFoundError(f"YOLO modeli bulunamadı: {model_path}. scripts/export_yolo.py çalıştırın.")
            session = make_session(model_path)
        self.session = session
        self._input = session.get_inputs()[0].name
        side = session.get_inputs()[0].shape[-1]
        self._fixed = isinstance(side, int)   # eski model yalnızca 640x640 kabul eder
        self.imgsz = side if self._fixed else imgsz
        names = [o.name for o in session.get_outputs()]
        self._outputs = [names[0]]
        if all(n in names for n, _ in FEATURES) and WEIGHTS.exists():
            self._outputs += [n for n, _ in FEATURES]

    @property
    def tells_on_from_off(self) -> bool:
        return len(self._outputs) > 1

    def forward(self, img: np.ndarray):
        """(ham çıktı, iç özellikler, ölçek, boşluk). img: uint8 BGR."""
        canvas, scale, pad = letterbox(img[..., :3], self.imgsz, square=self._fixed)
        blob = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out, *features = self.session.run(self._outputs, {self._input: np.ascontiguousarray(blob)})
        return out, [f[0] for f in features], scale, pad

    def _is_on(self, features, box: Box, scale, pad) -> bool:
        if not features:
            return True
        x, y, w, h = box
        return on_probability(features, (x * scale + pad[0], y * scale + pad[1], w * scale, h * scale)) >= ON_THRESHOLD

    def detect(self, img: np.ndarray) -> list[Box]:
        if img.size == 0:
            return []
        img = _as_uint8(img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        out, features, scale, pad = self.forward(img)
        dets = decode(out, scale, pad, img.shape[:2], self.class_ids, self.score_threshold, self.nms_threshold,
                      return_classes=True)
        if not self.screen_only:
            return [b for b, _ in dets]
        dets = [(b, c) for b, c in dets if is_screen_like(b) and self._is_on(features, b, scale, pad)]
        names = {v: k for k, v in COCO_IDS.items()}
        # yassı/uzun kutular (monitör ayağı, kaide, klavye) ekran değildir; kalanlarda yalnızca ekran bölgesi alınır
        keyboards = decode(out, scale, pad, img.shape[:2], (KEYBOARD_ID,), KEYBOARD_THRESHOLD, self.nms_threshold) \
            if any(names[c] == "laptop" for _, c in dets) else []
        return [find_screen(img, b, names[c], keyboards) for b, c in dets]
