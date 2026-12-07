"""Uyarlanabilir şiddet: bölge boyutuna göre çekirdek/blok boyutunu seçer."""
from .core import affected_rect, clip_box


def adaptive(img, boxes, strength=0.2, base="gaussian", expand=0.0, min_strength=3, **kwargs):
    """Her kutu için etkin şiddet = round(strength * min(w, h)), en az min_strength.

    strength burada kutunun kısa kenarına oran (0.2 = %20); büyük yüz büyük çekirdek alır, böylece
    farklı boyuttaki yüzlerde benzer anonimlik düzeyi korunur. base: "mosaic", "gaussian",
    "mean", "median", "motion" veya "shuffle". Diğer parametreler (shape, feather, impl, ...) base'e iletilir.
    """
    from . import METHODS  # döngüsel import'u önlemek için tembel
    if base == "adaptive" or base not in METHODS:
        raise ValueError(f"Geçersiz base: {base!r}. Seçenekler: {[m for m in METHODS if m != 'adaptive']}")
    if strength <= 0:
        raise ValueError("strength > 0 olmalı")
    out = img.copy()
    for box in boxes:
        x1, y1, x2, y2 = clip_box(box, img.shape, expand)
        if x2 <= x1 or y2 <= y1:
            continue
        k = max(int(min_strength), int(round(strength * min(x2 - x1, y2 - y1))))
        res = METHODS[base](img, [box], k, expand=expand, **kwargs)
        # Dışa yumuşatma kutunun etrafında pay değiştirir: o payı da kopyala.
        ax1, ay1, ax2, ay2 = affected_rect(box, img.shape, expand, kwargs.get("feather", 0.0))
        out[ay1:ay2, ax1:ax2] = res[ay1:ay2, ax1:ax2]
    return out
