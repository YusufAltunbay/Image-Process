"""Mozaik (pikselleştirme) ile bölge anonimleştirme."""
import numpy as np


def mosaic_region(region: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Bölgeyi block_size x block_size bloklara bölüp her bloğu ortalama rengiyle doldurur.

    Elle yazılmıştır (OpenCV resize kullanılmaz). Kenarda kalan eksik bloklar
    kendi boyutlarında ortalanır.

    Vektörel uygulama: np.add.reduceat ile önce satır, sonra sütun blokları
    toplanır, eleman sayısına bölünür ve np.repeat ile blok boyutuna açılır.
    Python döngüsü yoktur.
    """
    if block_size < 1:
        raise ValueError("block_size >= 1 olmalı")
    h, w = region.shape[:2]
    if h == 0 or w == 0:
        return region.copy()
    ys, xs = np.arange(0, h, block_size), np.arange(0, w, block_size)
    sums = np.add.reduceat(np.add.reduceat(region.astype(np.float64), ys, axis=0), xs, axis=1)
    rh = np.diff(np.append(ys, h))  # her blok satırının yüksekliği (kenar blokları kısa olabilir)
    rw = np.diff(np.append(xs, w))
    counts = np.outer(rh, rw)
    if region.ndim == 3:
        counts = counts[..., None]
    means = (sums / counts).astype(region.dtype)
    return np.repeat(np.repeat(means, rh, axis=0), rw, axis=1)


def adaptive_block_size(w: int, h: int, blocks: int, min_block: int = 2) -> int:
    """Yüzün uzun kenarı boyunca yaklaşık `blocks` adet blok olacak şekilde blok boyutu.

    Sabit blok boyutu büyük yüzleri zayıf, küçük yüzleri gereğinden güçlü gizler.
    Blok SAYISI sabitlenince her yüz aynı düzeyde bilgi kaybına uğrar.
    """
    if blocks < 1:
        raise ValueError("blocks >= 1 olmalı")
    return max(min_block, -(-max(w, h) // blocks))  # tavan bölme


def mosaic(img: np.ndarray, boxes, block_size: int = 16, expand: float = 0.0,
           blocks: int | None = None, min_block: int = 2) -> np.ndarray:
    """Görüntüdeki kutuları (x, y, w, h) mozaikler.

    expand: kutuyu oransal genişletir (0.2 = %20).
    blocks: verilirse blok boyutu her yüz için uyarlanır (uzun kenarda ~blocks blok);
            verilmezse sabit `block_size` kullanılır.
    """
    out = img.copy()
    H, W = img.shape[:2]
    for (x, y, w, h) in boxes:
        dx, dy = int(w * expand / 2), int(h * expand / 2)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(W, x + w + dx), min(H, y + h + dy)
        if x2 > x1 and y2 > y1:
            b = adaptive_block_size(x2 - x1, y2 - y1, blocks, min_block) if blocks else block_size
            out[y1:y2, x1:x2] = mosaic_region(img[y1:y2, x1:x2], b)
    return out
