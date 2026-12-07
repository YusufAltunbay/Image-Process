"""Mozaik (pikselleştirme) ile bölge anonimleştirme."""
import numpy as np

from .core import _extend_edges, _outward_feather, apply_to_boxes, shape_mask, to_dtype  # noqa: F401 (yeniden dışa aktarım)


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


def adaptive_block_size(w: int, h: int, blocks: int, min_block: int = 2) -> int:
    """Yüzün uzun kenarı boyunca yaklaşık `blocks` adet blok olacak şekilde blok boyutu.

    Sabit blok boyutu büyük yüzleri zayıf, küçük yüzleri gereğinden güçlü gizler.
    Blok SAYISI sabitlenince her yüz aynı düzeyde bilgi kaybına uğrar.
    """
    if blocks < 1:
        raise ValueError("blocks >= 1 olmalı")
    return max(min_block, -(-max(w, h) // blocks))  # tavan bölme


def mosaic(img: np.ndarray, boxes, block_size: int = 16, expand: float = 0.0,
           blocks: int | None = None, min_block: int = 2,
           shape: str = "rect", feather: float = 0.0) -> np.ndarray:
    """Görüntüdeki kutuları (x, y, w, h) mozaikler.

    expand: kutuyu oransal genişletir (0.2 = %20).
    blocks: verilirse blok boyutu her yüz için uyarlanır (uzun kenarda ~blocks blok);
            verilmezse sabit `block_size` kullanılır.
    shape: 'rect' (dikdörtgen) veya 'ellipse' (yüz şekline daha uygun, arka planı daha az bozar).
    feather: kenar yumuşatma genişliği, kutunun kısa kenarına oranla (0.1 = %10).
             Yumuşatma yalnızca dışarı doğrudur; şeklin içi tamamen mozaikli kalır.
    """
    def fn(region):
        b = adaptive_block_size(region.shape[1], region.shape[0], blocks, min_block) if blocks else block_size
        return mosaic_region(region, b)

    return apply_to_boxes(img, boxes, fn, expand, shape, feather)
