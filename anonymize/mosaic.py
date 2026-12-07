"""Mozaik (pikselleştirme) ile bölge anonimleştirme."""
import numpy as np

from .core import apply_to_boxes, to_dtype


def mosaic_region(region: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Bölgeyi block_size x block_size bloklara bölüp her bloğu ortalama rengiyle doldurur.

    Elle yazılmıştır (OpenCV resize kullanılmaz), vektörel çalışır. Kenarda kalan
    eksik bloklar kendi boyutlarında ortalanır. Gri (2B) ve renkli (3B) girdiyi destekler.
    """
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size >= 1 olmalı")
    h, w = region.shape[:2]
    if h == 0 or w == 0:
        return region.copy()
    ys = np.arange(0, h, block_size)
    xs = np.arange(0, w, block_size)
    sums = np.add.reduceat(np.add.reduceat(region.astype(np.float64), ys, axis=0), xs, axis=1)
    bh = np.diff(np.append(ys, h))
    bw = np.diff(np.append(xs, w))
    counts = np.outer(bh, bw).astype(np.float64)
    means = sums / (counts[..., None] if region.ndim == 3 else counts)
    means = np.repeat(np.repeat(means, bh, axis=0), bw, axis=1)
    return to_dtype(means, region.dtype)


def mosaic(img: np.ndarray, boxes, block_size: int = 16, expand: float = 0.0,
           shape: str = "rect", feather: float = 0.0) -> np.ndarray:
    """Görüntüdeki kutuları (x, y, w, h) mozaikler. expand: kutuyu oransal genişletir (0.2 = %20).

    shape="rect"|"ellipse", feather: kenar yumuşatma (bkz. core.make_mask)."""
    return apply_to_boxes(img, boxes, lambda r: mosaic_region(r, block_size), expand, shape, feather)
