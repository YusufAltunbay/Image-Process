"""Hareket bulanıklığı: belirli açıda doğrusal çekirdekle konvolüsyon."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .core import apply_to_boxes, to_dtype
from .filters import _pad, odd_kernel


def motion_kernel(k: int, angle: float = 0.0) -> np.ndarray:
    """k x k, toplamı 1 olan doğrusal çekirdek. angle derece (0 = yatay, 90 = dikey, saat yönünün tersi)."""
    k = odd_kernel(k)
    ker = np.zeros((k, k), np.float64)
    c = k // 2
    a = np.deg2rad(angle)
    dx, dy = np.cos(a), -np.sin(a)   # görüntüde y aşağı doğru
    for t in np.linspace(-c, c, 4 * k + 1):
        x, y = c + t * dx, c + t * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for yy, xx, wgt in ((y0, x0, (1 - fx) * (1 - fy)), (y0, x0 + 1, fx * (1 - fy)),
                            (y0 + 1, x0, (1 - fx) * fy), (y0 + 1, x0 + 1, fx * fy)):
            if 0 <= yy < k and 0 <= xx < k:
                ker[yy, xx] += wgt
    return ker / ker.sum()


def convolve2d(region: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Elle yazılmış 2B korelasyon (reflect101 kenar). float64 döner."""
    k = kernel.shape[0]
    a = _pad(region.astype(np.float64), k // 2, "reflect101")
    win = sliding_window_view(a, (k, k), axis=(0, 1))   # (H, W, [C,] k, k)
    return np.einsum("...ij,ij->...", win, kernel)


def motion_region(region, k, angle=0.0, impl="cv"):
    ker = motion_kernel(k, angle)
    if impl == "manual":
        return to_dtype(convolve2d(region, ker), region.dtype)
    if impl == "cv":
        return cv2.filter2D(region, -1, ker.astype(np.float32 if region.dtype != np.float64 else np.float64))
    raise ValueError(f"impl 'cv' veya 'manual' olmalı, gelen: {impl!r}")


def motion(img, boxes, strength=15, expand=0.0, impl="cv", shape="rect", feather=0.0, angle=0.0):
    """Hareket bulanıklığı. strength=çizgi uzunluğu (piksel), angle=derece."""
    return apply_to_boxes(img, boxes, lambda r: motion_region(r, strength, angle, impl), expand, shape, feather)
