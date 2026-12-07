"""Tüm yöntemlerin paylaştığı kutu işleme çekirdeği.

Kutu formatı: (x, y, w, h), piksel cinsinden, sol-üst köşe + genişlik/yükseklik.
"""
import cv2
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
    dx, dy = int(round(w * expand / 2)), int(round(h * expand / 2))  # detection.boxes.expand_box ile aynı
    return max(0, x - dx), max(0, y - dy), min(W, x + w + dx), min(H, y + h + dy)


def shape_mask(h: int, w: int, shape: str, off_y: int = 0, off_x: int = 0,
               box_h: int | None = None, box_w: int | None = None) -> np.ndarray:
    """h x w boyutunda float maske; kutu (off_y, off_x, box_h, box_w) içinde 1.

    shape='rect' -> kutunun tamamı, shape='ellipse' -> kutuya içten teğet elips.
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
    soft = np.clip(soft * 2.0, 0.0, 1.0)  # kenar 0.5 -> 1, gradyan tamamen dışarıda
    return np.maximum(mask, soft)


def _extend_edges(mos: np.ndarray, oy: int, ox: int, bh: int, bw: int) -> np.ndarray:
    """Kutu dışındaki payı kutunun en yakın kenar pikseliyle doldurur (anonim bilgi
    dışarı taşmaz, orijinal yüz detayı da kullanılmaz)."""
    yi = np.clip(np.arange(mos.shape[0]), oy, oy + bh - 1)
    xi = np.clip(np.arange(mos.shape[1]), ox, ox + bw - 1)
    return mos[yi][:, xi]


def feather_radius(bw: int, bh: int, feather: float) -> int:
    """Yumuşatma yarıçapı (piksel): feather * kutunun kısa kenarı."""
    return int(round(feather * min(bw, bh))) if feather > 0 else 0


def affected_rect(box, shape, expand: float = 0.0, feather: float = 0.0):
    """Bir kutunun anonimleştirmeyle DEĞİŞEBİLECEK en geniş dikdörtgeni (x1, y1, x2, y2).

    Dışa doğru yumuşatma kutunun etrafında feather * kısa kenar kadar pay bırakır.
    """
    H, W = shape[:2]
    x1, y1, x2, y2 = clip_box(box, shape, expand)
    if x2 <= x1 or y2 <= y1:
        return x1, y1, x2, y2
    r = feather_radius(x2 - x1, y2 - y1, feather)
    return max(0, x1 - r), max(0, y1 - r), min(W, x2 + r), min(H, y2 + r)


def apply_to_boxes(img: np.ndarray, boxes, region_fn, expand: float = 0.0,
                   shape: str = "rect", feather: float = 0.0) -> np.ndarray:
    """Her kutudaki bölgeye region_fn(region) uygular.

    region_fn, aynı şekil ve dtype'ta bir dizi döndürmelidir ve yalnızca kutunun kendi
    piksellerini görür (kutu dışından piksel sızmaz). Kutular sırayla uygulanır; çakışmada hiçbir
    kutu önceki kutunun anonimleştirdiği pikselleri orijinale döndürmez.
    shape: 'rect' veya 'ellipse' (elips köşeleri orijinal kalır; tam kapatma için expand kullanın).
    feather: kutunun kısa kenarına oranla kenar yumuşatma; yalnızca DIŞARI doğrudur, şeklin içi
             tamamen anonim kalır. Yumuşatma kutunun etrafında feather*kısa kenar kadar pay değiştirir
             (bkz. affected_rect).
    """
    if shape not in ("rect", "ellipse"):
        raise ValueError("shape 'rect' veya 'ellipse' olmalı")
    if feather < 0:
        raise ValueError("feather >= 0 olmalı")
    out = img.copy()
    H, W = img.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, img.shape, expand)
        if x2 <= x1 or y2 <= y1:
            continue
        bw, bh = x2 - x1, y2 - y1
        processed = region_fn(img[y1:y2, x1:x2])
        if shape == "rect" and feather <= 0:  # hızlı yol
            out[y1:y2, x1:x2] = processed
            continue
        r = feather_radius(bw, bh, feather)
        px1, py1, px2, py2 = max(0, x1 - r), max(0, y1 - r), min(W, x2 + r), min(H, y2 + r)
        oy, ox = y1 - py1, x1 - px1
        mos = img[py1:py2, px1:px2].copy()
        mos[oy:oy + bh, ox:ox + bw] = processed
        if r > 0:
            mos = _extend_edges(mos, oy, ox, bh, bw)
        alpha = _outward_feather(shape_mask(py2 - py1, px2 - px1, shape, oy, ox, bh, bw), r)
        if img.ndim == 3:
            alpha = alpha[..., None]
        # Arka plan ORİJİNAL değil, o ana kadarki çıktıdır: çakışan kutularda elips köşeleri/yumuşatma payı
        # önceki kutunun anonimleştirilmiş pikselleriyle karışır, orijinal yüz geri yazılmaz.
        bg = out[py1:py2, px1:px2]
        blended = alpha * mos.astype(np.float32) + (1 - alpha) * bg.astype(np.float32)
        out[py1:py2, px1:px2] = to_dtype(blended, img.dtype)
    return out
