"""Mozaik (pikselleştirme) ile bölge anonimleştirme."""
import numpy as np


def mosaic_region(region: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Bölgeyi block_size x block_size bloklara bölüp her bloğu ortalama rengiyle doldurur.

    Elle yazılmıştır (OpenCV resize kullanılmaz). Kenarda kalan eksik bloklar
    kendi boyutlarında ortalanır.
    """
    if block_size < 1:
        raise ValueError("block_size >= 1 olmalı")
    out = region.copy()
    h, w = region.shape[:2]
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = region[y:y + block_size, x:x + block_size]
            out[y:y + block_size, x:x + block_size] = block.mean(axis=(0, 1)).astype(region.dtype)
    return out


def mosaic(img: np.ndarray, boxes, block_size: int = 16, expand: float = 0.0) -> np.ndarray:
    """Görüntüdeki kutuları (x, y, w, h) mozaikler. expand: kutuyu oransal genişletir (0.2 = %20)."""
    out = img.copy()
    H, W = img.shape[:2]
    for (x, y, w, h) in boxes:
        dx, dy = int(w * expand / 2), int(h * expand / 2)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(W, x + w + dx), min(H, y + h + dy)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = mosaic_region(img[y1:y2, x1:x2], block_size)
    return out
