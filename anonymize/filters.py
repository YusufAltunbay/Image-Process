"""Gauss, ortalama ve medyan bulanıklaştırma.

Her filtrenin iki gerçeklemesi var:
  * impl="cv"     -> OpenCV hazır fonksiyonu
  * impl="manual" -> NumPy ile elle yazılmış konvolüsyon / sıralama filtresi
strength = çekirdek boyutu (çift verilirse +1 ile tek yapılır).
Filtreler yalnızca bölgenin kendi pikselleriyle çalışır; kutu dışından piksel sızmaz.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .core import apply_to_boxes, to_dtype

_CHUNK_ELEMS = 4_000_000  # medyan için bellek bütçesi (pencere elemanı sayısı)


def odd_kernel(k) -> int:
    k = int(k)
    if k < 1:
        raise ValueError("çekirdek boyutu >= 1 olmalı")
    return k if k % 2 == 1 else k + 1


def default_sigma(k: int) -> float:
    """OpenCV'nin sigma<=0 iken kullandığı değer."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


# OpenCV, sigma verilmediğinde k<=7 için bu sabit çekirdekleri kullanır.
_CV_FIXED = {
    1: [1.0],
    3: [0.25, 0.5, 0.25],
    5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
    7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
}


def gaussian_kernel_1d(k: int, sigma: float = None) -> np.ndarray:
    k = odd_kernel(k)
    if (sigma is None or sigma <= 0) and k in _CV_FIXED:
        return np.array(_CV_FIXED[k])
    sigma = default_sigma(k) if sigma is None or sigma <= 0 else sigma
    x = np.arange(k) - k // 2
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _pad_index(n: int, p: int, mode: str) -> np.ndarray:
    """n uzunluklu eksen için p taşmalı indeks dizisi (p, n'den büyük olabilir)."""
    idx = np.arange(-p, n + p)
    if mode == "edge":
        return np.clip(idx, 0, n - 1)
    if n == 1:
        return np.zeros_like(idx)
    period = 2 * (n - 1)  # reflect101: kenar piksel tekrarlanmaz (cv2 varsayılanı)
    idx = np.abs(idx) % period
    return np.where(idx >= n, period - idx, idx)


def _pad(a: np.ndarray, p: int, mode: str) -> np.ndarray:
    a = a[_pad_index(a.shape[0], p, mode)]
    return a[:, _pad_index(a.shape[1], p, mode)]


def convolve_separable(region: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Ayrılabilir 2B konvolüsyon (satır sonra sütun), elle yazılmış. float64 döner."""
    p = len(kernel_1d) // 2
    a = _pad(region.astype(np.float64), p, "reflect101")
    # Yatay geçiş
    win = sliding_window_view(a, len(kernel_1d), axis=1)  # (H+2p, W, [C,] k)
    a = win @ kernel_1d
    # Dikey geçiş
    win = sliding_window_view(a, len(kernel_1d), axis=0)  # (H, W, [C,] k)
    return win @ kernel_1d


def gaussian_manual(region, k, sigma=None):
    return to_dtype(convolve_separable(region, gaussian_kernel_1d(k, sigma)), region.dtype)


def mean_manual(region, k):
    k = odd_kernel(k)
    return to_dtype(convolve_separable(region, np.full(k, 1.0 / k)), region.dtype)


def median_manual(region, k):
    """Elle yazılmış medyan filtresi (kenarlarda en yakın pikseli tekrarlar, cv2.medianBlur gibi)."""
    k = odd_kernel(k)
    p = k // 2
    h, w = region.shape[:2]
    a = _pad(region, p, "edge")
    win = sliding_window_view(a, (k, k), axis=(0, 1))  # (H, W, [C,] k, k)
    channels = 1 if region.ndim == 2 else region.shape[2]
    rows = max(1, _CHUNK_ELEMS // (w * channels * k * k))
    mid = (k * k) // 2
    out = np.empty_like(region)
    for r in range(0, h, rows):
        chunk = win[r:r + rows]
        flat = chunk.reshape(chunk.shape[:chunk.ndim - 2] + (k * k,))
        out[r:r + rows] = np.partition(flat, mid, axis=-1)[..., mid]
    return out


def gaussian_cv(region, k, sigma=None):
    k = odd_kernel(k)
    return cv2.GaussianBlur(region, (k, k), 0 if sigma is None else sigma)


def mean_cv(region, k):
    k = odd_kernel(k)
    return cv2.blur(region, (k, k))


def median_cv(region, k):
    k = odd_kernel(k)
    # cv2.medianBlur: k<=5 için uint8/uint16/float32, k>5 için yalnızca uint8 destekler; gerisi manuel.
    if region.dtype not in (np.uint8, np.uint16, np.float32) or (k > 5 and region.dtype != np.uint8):
        return median_manual(region, k)
    return cv2.medianBlur(region, k)


_IMPLS = {
    "gaussian": {"cv": gaussian_cv, "manual": gaussian_manual},
    "mean": {"cv": mean_cv, "manual": mean_manual},
    "median": {"cv": median_cv, "manual": median_manual},
}


def _make_method(name):
    def method(img, boxes, strength=15, expand=0.0, impl="cv", shape="rect", feather=0.0, **kw):
        if impl not in _IMPLS[name]:
            raise ValueError(f"impl 'cv' veya 'manual' olmalı, gelen: {impl!r}")
        fn = _IMPLS[name][impl]
        return apply_to_boxes(img, boxes, lambda r: fn(r, strength, **kw), expand, shape, feather)

    method.__name__ = name
    method.__doc__ = f"{name} bulanıklaştırma. strength=çekirdek boyutu, impl='cv'|'manual'."
    return method


gaussian = _make_method("gaussian")
mean = _make_method("mean")
median = _make_method("median")
