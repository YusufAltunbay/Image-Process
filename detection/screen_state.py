"""Bulunan cihazın ekranı bize dönük ve açık mı?

YOLO `laptop`/`tv`/`cell phone` cihazını bulur; kapalı ekranı, dizüstü kapağını ve telefon arkasını da aynı sınıfta
verir. Burada YOLO'nun aynı geçişte zaten hesapladığı iç özellikler (`feat16`, `feat32` çıktıları) cihaz kutusunun
tamamında ve ortasında özetlenir, küçük bir doğrusal sınıflandırıcıya verilir; ek süre 1 ms'nin altındadır.
Ağırlıklar: models/screen_on.npz (scripts/train_screen_state.py). Ölçüm: results/screen_state_eval.md

Emin olunamayan ekran açık sayılır: açık ekranı kaçırmak, kapalı ekranı sansürlemekten pahalıdır.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "screen_on.npz"
FEATURES = (("feat16", 16), ("feat32", 32))  # (model çıktısı, adım)
THRESHOLD = 0.33   # açık olma olasılığı bunun altındaysa sansürlenmez
MIN_SIDE = 40      # model girişinde uzun kenarı bundan kısa cihazda karar verilmez, açık sayılır
CENTER = (0.2, 0.12, 0.6, 0.4)  # kutunun ortası (x, y, w, h oranı): dizüstünde klavyeyi değil ekranı görür


def _pool(fmap: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    H, W = fmap.shape[1:]
    x1, y1 = int(np.clip(np.floor(x + 0.25), 0, W - 1)), int(np.clip(np.floor(y + 0.25), 0, H - 1))
    x2, y2 = int(np.clip(np.ceil(x + w - 0.25), x1 + 1, W)), int(np.clip(np.ceil(y + h - 0.25), y1 + 1, H))
    cells = fmap[:, y1:y2, x1:x2].reshape(fmap.shape[0], -1)
    return np.concatenate([cells.mean(1), cells.max(1)])


def describe(features, box) -> np.ndarray:
    """features: FEATURES sırasında (C, H, W) haritalar. box: model girişi koordinatlarında (x, y, w, h)."""
    x, y, w, h = box
    cx, cy, cw, ch = CENTER
    regions = (box, (x + w * cx, y + h * cy, w * cw, h * ch))
    return np.concatenate([_pool(f, *(v / step for v in r)) for f, (_, step) in zip(features, FEATURES) for r in regions])


@lru_cache(maxsize=1)
def _weights():
    with np.load(WEIGHTS) as z:
        return z["mean"], z["scale"], z["coef"], float(z["intercept"])


def on_probability(features, box) -> float:
    """Ekranın bize dönük ve açık olma olasılığı (0-1); çok küçük cihazda 1."""
    if max(box[2:]) < MIN_SIDE:
        return 1.0
    mean, scale, coef, intercept = _weights()
    return float(1 / (1 + np.exp(-((describe(features, box) - mean) / scale @ coef + intercept))))
