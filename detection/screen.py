"""Cihaz kutusunun içinde yalnızca ekran bölgesini kestirir.

COCO YOLO `laptop`/`tv`/`cell phone` kutusu cihazın tamamını verir (taban, klavye, monitör ayağı...).
Mahremiyet için gereken yalnızca ekrandır. Ekranı görüntüden ayrıca bulmak (dörtgen/kontur analizi)
gerçek fotoğraflarda güvenilir çıkmadı (yanlış küçük dörtgen ekranı kaçırır); bu yüzden kutu şekline
ve sınıfa dayalı, kaçırmayı tercih etmeyen basit kurallar kullanılır:

- dikey (en-boy < PORTRAIT_ASPECT) `laptop`/`tv` kutusu aslında tablet/telefondur → kutunun tamamı;
- yatay `laptop`: üst LAPTOP_FRACTION (kalanı klavye tabanı), yatay `tv` (monitör): üst TV_FRACTION
  (kalanı çene/ayak); `cell phone`: tamamı;
- çok yassı/uzun kutular (monitör ayağı, kaide, klavye) ekran değildir ve atılır.

Oranlar ekranın gerçek payının biraz üstünde tutuldu: kaçırmak fazla sansürlemekten pahalıdır.
Sınır: sınıf adıyla standındaki bir tablet ile açık dizüstü ayrılamaz; tabletin alt kenarı açıkta kalabilir.
"""
import numpy as np

from .base import Box

LAPTOP_FRACTION = 0.80
TV_FRACTION = 0.90
PORTRAIT_ASPECT = 0.9
# Bundan yassı/uzun kutular ekran değildir (monitör ayağı/kaidesi, klavye)
REJECT_ASPECT = 3.2


def is_screen_like(box: Box) -> bool:
    """Çok yassı veya çok uzun kutular (ayak, kaide, klavye) ekran değildir."""
    _, _, w, h = box
    if w <= 0 or h <= 0:
        return False
    return 1 / REJECT_ASPECT <= w / h <= REJECT_ASPECT


def find_screen(img: np.ndarray, box: Box, cls: str = "tv") -> Box:
    """`box` (cihaz kutusu) içindeki ekran bölgesini (x, y, w, h) döndürür; kutu görüntüye kırpılır."""
    x0, y0, bw, bh = (int(v) for v in box)
    H, W = img.shape[:2]
    cx1, cy1, cx2, cy2 = max(0, x0), max(0, y0), min(W, x0 + bw), min(H, y0 + bh)
    if cx2 <= cx1 or cy2 <= cy1:
        return (x0, y0, bw, bh)
    x0, y0, bw, bh = cx1, cy1, cx2 - cx1, cy2 - cy1
    if cls == "cell phone" or bw / bh < PORTRAIT_ASPECT:
        return (x0, y0, bw, bh)
    frac = LAPTOP_FRACTION if cls == "laptop" else TV_FRACTION
    return (x0, y0, bw, max(1, int(round(bh * frac))))
