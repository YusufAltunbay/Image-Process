"""Tüm yöntemlerin paylaştığı kutu işleme çekirdeği.

Kutu formatı: (x, y, w, h), piksel cinsinden, sol-üst köşe + genişlik/yükseklik.
"""
import numpy as np


def to_dtype(arr: np.ndarray, dtype) -> np.ndarray:
    """Float sonucu yuvarlayıp hedef dtype'a güvenle çevirir."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(dtype)
    return arr.astype(dtype)


def clip_box(box, shape, expand: float = 0.0):
    """Kutuyu oransal genişletip görüntü sınırlarına kırpar. (x1, y1, x2, y2) döner."""
    H, W = shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    dx, dy = int(w * expand / 2), int(h * expand / 2)
    return max(0, x - dx), max(0, y - dy), min(W, x + w + dx), min(H, y + h + dy)


def apply_to_boxes(img: np.ndarray, boxes, region_fn, expand: float = 0.0) -> np.ndarray:
    """Her kutudaki bölgeye region_fn(region) uygular. Kutu dışına dokunulmaz.

    region_fn, aynı şekil ve dtype'ta bir dizi döndürmelidir.
    """
    out = img.copy()
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, img.shape, expand)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = region_fn(img[y1:y2, x1:x2])
    return out
