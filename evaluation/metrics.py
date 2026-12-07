"""Görüntü kalitesi ve sızıntı metrikleri.

Önemli: SSIM/PSNR'ı yalnızca kutu DIŞINDA ölçmek anlamsızdır (dokunulmayan piksel => SSIM=1).
Yöntemleri ayıran ölçüm kutu İÇİndeki benzerliktir (düşük benzerlik = güçlü anonimleştirme,
ama aynı zamanda daha çok bilgi kaybı). Kutu dışı yalnızca sızıntı/yan etki doğrulamasıdır.
"""
import numpy as np
from skimage.metrics import structural_similarity

from anonymize.core import affected_rect, clip_box, shape_mask


PSNR_CAP = 100.0  # box_metrics içinde sonsuz PSNR bu değere kırpılır (değişmemiş kutu ortalamayı bozmasın)


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = None) -> float:
    """Tepe sinyal/gürültü oranı (dB). Aynı görüntülerde inf döner."""
    if a.shape != b.shape:
        raise ValueError("şekiller eşit olmalı")
    if data_range is None:
        data_range = 255.0 if a.dtype == np.uint8 else (65535.0 if a.dtype == np.uint16 else 1.0)
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = None) -> float:
    """SSIM (ortalama). Pencere, küçük bölgelere uyacak şekilde 7'ye kadar küçültülür.
    Kısa kenarı <3 piksel olan bölge için nan döner."""
    if a.shape != b.shape:
        raise ValueError("şekiller eşit olmalı")
    side = min(a.shape[:2])
    if side < 3:
        return float("nan")
    win = min(7, side if side % 2 else side - 1)
    if data_range is None:
        data_range = 255.0 if a.dtype == np.uint8 else (65535.0 if a.dtype == np.uint16 else 1.0)
    return float(structural_similarity(a, b, win_size=win, data_range=data_range,
                                       channel_axis=2 if a.ndim == 3 else None))


def box_union_mask(shape, boxes, expand: float = 0.0, feather: float = 0.0) -> np.ndarray:
    """Kutuların (expand ve dışa yumuşatma payı uygulanmış, kırpılmış) birleşimi için bool maske."""
    m = np.zeros(shape[:2], bool)
    for box in boxes:
        x1, y1, x2, y2 = affected_rect(box, shape, expand, feather)
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = True
    return m


def leakage(orig: np.ndarray, anon: np.ndarray, boxes, expand: float = 0.0, feather: float = 0.0) -> int:
    """Kutu (ve varsa yumuşatma payı) DIŞINDA orijinalden farklı olan piksel sayısı. 0 olmalı (yan etki yok).

    Anonimleştirmede feather kullandıysanız aynı değeri burada da verin."""
    outside = ~box_union_mask(orig.shape, boxes, expand, feather)
    diff = orig != anon
    if diff.ndim == 3:
        diff = diff.any(axis=2)
    return int((diff & outside).sum())


def _masked_metrics(a, b, mask):
    """a, b: (h, w[, c]) bölgeler, mask: (h, w) bool. Yalnızca maske içi piksellerde PSNR ve SSIM."""
    if not mask.any():
        return float("nan"), float("nan")
    ra, rb = a.astype(np.float64)[mask], b.astype(np.float64)[mask]
    data_range = 255.0 if a.dtype == np.uint8 else (65535.0 if a.dtype == np.uint16 else 1.0)
    mse = np.mean((ra - rb) ** 2)
    p = float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))
    side = min(a.shape[:2])
    if side < 3:
        return p, float("nan")
    win = min(7, side if side % 2 else side - 1)
    _, smap = structural_similarity(a, b, win_size=win, data_range=data_range,
                                    channel_axis=2 if a.ndim == 3 else None, full=True)
    pad = (win - 1) // 2  # skimage da SSIM ortalamasında bu kenar payını atar; tutarlı olsun diye aynısı
    inner = np.zeros_like(mask)
    inner[pad:mask.shape[0] - pad, pad:mask.shape[1] - pad] = True
    use = mask & inner
    return p, float(smap[use].mean() if use.any() else smap[mask].mean())


def box_metrics(orig: np.ndarray, anon: np.ndarray, boxes, expand: float = 0.0, feather: float = 0.0,
                full_ssim: bool = True, shape: str = "rect") -> dict:
    """Kutular içindeki ortalama PSNR/SSIM (kutu başına hesaplanıp ortalanır), tüm görüntü SSIM'i ve sızıntı.

    shape="ellipse" iken kalite yalnızca ELİPS İÇİ piksellerde ölçülür: dokunulmayan dikdörtgen köşeleri
    (~%21) metrikleri yapay olarak yükseltmesin. Sızıntı kontrolü her durumda kutu + yumuşatma payı dışıdır.
    full_ssim=False tüm görüntü SSIM'ini atlar (nan döner; büyük görüntülerde en pahalı adım).
    Değişmemiş kutunun PSNR'ı PSNR_CAP (100 dB) sayılır; böylece "anonimleşmemiş kutu" ortalamada görünür kalır."""
    ps, ss = [], []
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, orig.shape, expand)
        if x2 <= x1 or y2 <= y1:
            continue
        a, b = orig[y1:y2, x1:x2], anon[y1:y2, x1:x2]
        if shape == "ellipse":
            p, s = _masked_metrics(a, b, shape_mask(y2 - y1, x2 - x1, "ellipse") > 0)
        else:
            p, s = psnr(a, b), ssim(a, b)
        ps.append(min(p, PSNR_CAP))
        ss.append(s)
    valid_ssim = [s for s in ss if not np.isnan(s)]
    return {
        "psnr_in": float(np.mean(ps)) if ps else float("nan"),
        "ssim_in": float(np.mean(valid_ssim)) if valid_ssim else float("nan"),
        "ssim_full": ssim(orig, anon) if full_ssim else float("nan"),
        "leak_px": leakage(orig, anon, boxes, expand, feather),
    }
