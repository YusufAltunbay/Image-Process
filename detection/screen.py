"""Cihaz kutusunun içinde yalnızca ekran bölgesini bulur.

COCO YOLO `laptop`/`tv`/`cell phone` kutusu cihazın tamamını verir (taban, klavye, monitör ayağı...).
Mahremiyet için gereken yalnızca ekrandır. Kutunun içinde dikdörtgensel (dörtgen) en büyük yüzeyi
kenar/kontur analiziyle arar; bulunamazsa sınıfa özgü oranlarla ekran kısmını kestirir.
"""
import cv2
import numpy as np

from .base import Box

# Bulunamazsa kullanılan varsayılan ekran payları (cihaz kutusuna göre, üstten)
# Mahremiyette kaçırmak fazla sansürlemekten pahalı: oranlar ekranın gerçek payının biraz üstünde tutuldu
FALLBACK_HEIGHT = {"laptop": 0.70, "tv": 0.88, "cell phone": 1.0}
# Ekran dörtgeni, cihaz kutusunun alanının bu aralığında olmalı
MIN_AREA_FRAC, MAX_AREA_FRAC = 0.2, 0.98
# Ekran (w/h) en-boy oranı: yatay veya dikey (telefon/tablet) olabilir
MIN_ASPECT, MAX_ASPECT = 0.35, 2.8
# Bundan yassı/uzun kutular ekran değildir (monitör ayağı/kaidesi, kapalı dizüstü, klavye)
REJECT_ASPECT = 3.2


def is_screen_like(box: Box) -> bool:
    """Çok yassı veya çok uzun kutular (ayak, kaide, kapalı dizüstü kenarı) ekran değildir."""
    _, _, w, h = box
    if w <= 0 or h <= 0:
        return False
    return 1 / REJECT_ASPECT <= w / h <= REJECT_ASPECT


def _quads(gray: np.ndarray):
    """Gri görüntüde dışbükey dörtgen adayları: (x, y, w, h, dörtgen/sınır dikdörtgeni oranı)."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        x, y, w, h = cv2.boundingRect(approx)
        if w < 8 or h < 8:
            continue
        fill = cv2.contourArea(approx) / float(w * h)
        out.append((x, y, w, h, fill))
    return out


def find_screen(img: np.ndarray, box: Box, cls: str = "tv") -> Box:
    """`box` içindeki ekran bölgesini (x, y, w, h) orijinal görüntü koordinatlarında döndürür."""
    x0, y0, bw, bh = (int(v) for v in box)
    H, W = img.shape[:2]
    # Görüntüye kırp (negatif başlangıç dilimlemede yanlış bölgeyi keserdi)
    cx1, cy1, cx2, cy2 = max(0, x0), max(0, y0), min(W, x0 + bw), min(H, y0 + bh)
    if cx2 <= cx1 or cy2 <= cy1:
        return (x0, y0, bw, bh)
    x0, y0, bw, bh = cx1, cy1, cx2 - cx1, cy2 - cy1
    crop = img[y0:y0 + bh, x0:x0 + bw]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    area = float(bw * bh)
    best, best_score = None, 0.0
    for (x, y, w, h, fill) in _quads(gray):
        frac = w * h / area
        if not (MIN_AREA_FRAC <= frac <= MAX_AREA_FRAC) or fill < 0.8:
            continue
        if not (MIN_ASPECT <= w / h <= MAX_ASPECT):
            continue
        score = frac * fill
        if cls == "laptop":  # ekran üst yarıda; klavye yüzeyi dörtgeni alttadır
            score *= 1.5 if y + h / 2 < bh * 0.6 else 0.5
        if score > best_score:
            best, best_score = (x, y, w, h), score
    if best is not None:
        x, y, w, h = best
        return (int(x0 + x), int(y0 + y), int(w), int(h))
    return (x0, y0, bw, max(1, int(round(bh * FALLBACK_HEIGHT.get(cls, 1.0)))))
