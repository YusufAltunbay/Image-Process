"""Mozaik (pikselleştirme) ile bölge anonimleştirme."""
import cv2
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


def shape_mask(h: int, w: int, shape: str, off_y: int = 0, off_x: int = 0,
               box_h: int | None = None, box_w: int | None = None) -> np.ndarray:
    """h x w boyutunda float maske; kutu (off_y, off_x, box_h, box_w) içinde 1.

    shape='rect' → kutunun tamamı, shape='ellipse' → kutuya içten teğet elips.
    """
    box_h, box_w = box_h or h, box_w or w
    mask = np.zeros((h, w), np.float32)
    if shape == "rect":
        mask[off_y:off_y + box_h, off_x:off_x + box_w] = 1.0
    elif shape == "ellipse":
        cy, cx = off_y + (box_h - 1) / 2, off_x + (box_w - 1) / 2
        yy, xx = np.ogrid[:h, :w]
        mask[((yy - cy) / (box_h / 2)) ** 2 + ((xx - cx) / (box_w / 2)) ** 2 <= 1.0] = 1.0
    else:
        raise ValueError("shape 'rect' veya 'ellipse' olmalı")
    return mask


def _outward_feather(mask: np.ndarray, radius: int) -> np.ndarray:
    """Maskenin kenarını DIŞARI doğru yumuşatır; maskenin içi tam 1 kalır
    (yumuşatma yüzün hiçbir pikselini açığa çıkarmaz)."""
    if radius < 1:
        return mask
    k = 2 * radius + 1
    soft = cv2.GaussianBlur(mask, (k, k), 0)
    soft = np.clip(soft * 2.0, 0.0, 1.0)  # kenar 0.5 → 1, gradyan tamamen dışarıda
    return np.maximum(mask, soft)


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
    out = img.copy()
    H, W = img.shape[:2]
    for (x, y, w, h) in boxes:
        dx, dy = int(w * expand / 2), int(h * expand / 2)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(W, x + w + dx), min(H, y + h + dy)
        if x2 <= x1 or y2 <= y1:
            continue
        bw, bh = x2 - x1, y2 - y1
        b = adaptive_block_size(bw, bh, blocks, min_block) if blocks else block_size

        if shape == "rect" and feather <= 0:  # hızlı yol: düz dikdörtgen
            out[y1:y2, x1:x2] = mosaic_region(img[y1:y2, x1:x2], b)
            continue

        # Yumuşatma için kutunun dışına pay bırak, mozaiği bu genişletilmiş alanda hesapla.
        r = int(round(feather * min(bw, bh)))
        px1, py1 = max(0, x1 - r), max(0, y1 - r)
        px2, py2 = min(W, x2 + r), min(H, y2 + r)
        patch = img[py1:py2, px1:px2]
        # Blok ızgarası kutunun köşesine hizalı kalsın diye kutudan başlatılır.
        mos = patch.copy()
        oy, ox = y1 - py1, x1 - px1
        mos[oy:oy + bh, ox:ox + bw] = mosaic_region(patch[oy:oy + bh, ox:ox + bw], b)
        if r > 0:  # pay bölgesi: kutu kenarındaki blok renklerini dışarı uzat
            mos = _extend_edges(mos, oy, ox, bh, bw)
        mask = shape_mask(py2 - py1, px2 - px1, shape, oy, ox, bh, bw)
        alpha = _outward_feather(mask, r)[..., None] if img.ndim == 3 else _outward_feather(mask, r)
        out[py1:py2, px1:px2] = (alpha * mos + (1 - alpha) * patch).astype(img.dtype)
    return out


def _extend_edges(mos: np.ndarray, oy: int, ox: int, bh: int, bw: int) -> np.ndarray:
    """Kutu dışındaki payı kutunun en yakın kenar pikseliyle doldurur (mozaik bilgisi
    dışarı taşmaz, orijinal yüz detayı da kullanılmaz)."""
    yi = np.clip(np.arange(mos.shape[0]), oy, oy + bh - 1)
    xi = np.clip(np.arange(mos.shape[1]), ox, ox + bw - 1)
    return mos[yi][:, xi]
