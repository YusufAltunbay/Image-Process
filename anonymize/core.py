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


def make_mask(h: int, w: int, shape: str = "rect", feather: float = 0.0) -> np.ndarray:
    """(h, w) float32 maske, 0..1. 1 = anonimleştirilmiş piksel, 0 = orijinal piksel.

    shape:   "rect" (tüm kutu) veya "ellipse" (kutuya içten teğet elips).
    feather: kenar yumuşatma genişliği, yarım kenara oranla (0 = sert kenar, 0.3 = iç yarıçapın %30'u).
             Yumuşatma maskeyi *içeri* doğru geçirir; kutu dışına taşmaz.
    """
    if shape not in ("rect", "ellipse"):
        raise ValueError(f"shape 'rect' veya 'ellipse' olmalı, gelen: {shape!r}")
    if not 0 <= feather <= 1:
        raise ValueError("feather 0 ile 1 arasında olmalı")
    ny = (np.arange(h) + 0.5 - h / 2) / (h / 2)   # [-1, 1] normalize koordinatlar
    nx = (np.arange(w) + 0.5 - w / 2) / (w / 2)
    if shape == "ellipse":
        depth = 1.0 - np.sqrt(ny[:, None] ** 2 + nx[None, :] ** 2)   # kenarda 0, merkezde 1
        hard = depth >= 0
    else:
        depth = 1.0 - np.maximum(np.abs(ny)[:, None], np.abs(nx)[None, :])
        hard = np.ones((h, w), bool)
    if feather == 0:
        return hard.astype(np.float32)
    return np.where(hard, np.clip(depth / feather, 0, 1), 0).astype(np.float32)


def apply_to_boxes(img: np.ndarray, boxes, region_fn, expand: float = 0.0,
                   shape: str = "rect", feather: float = 0.0) -> np.ndarray:
    """Her kutudaki bölgeye region_fn(region) uygular. Kutu dışına dokunulmaz.

    region_fn, aynı şekil ve dtype'ta bir dizi döndürmelidir. shape/feather için make_mask'a bakın.
    Elips köşeleri ve yumuşatılmış kenarlar orijinal pikselleri kısmen korur; yüzü tam
    kapatmak için expand ile kutuyu büyütün.
    """
    make_mask(1, 1, shape, feather)  # parametre doğrulaması
    out = img.copy()
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, img.shape, expand)
        if x2 <= x1 or y2 <= y1:
            continue
        region = img[y1:y2, x1:x2]
        processed = region_fn(region)
        if shape == "rect" and feather == 0:
            out[y1:y2, x1:x2] = processed
            continue
        m = make_mask(y2 - y1, x2 - x1, shape, feather)
        if region.ndim == 3:
            m = m[..., None]
        blended = m * processed.astype(np.float32) + (1 - m) * region.astype(np.float32)
        out[y1:y2, x1:x2] = to_dtype(blended, region.dtype)
    return out
