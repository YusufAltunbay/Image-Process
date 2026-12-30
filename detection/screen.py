"""Cihaz kutusunun içinde yalnızca ekran bölgesini kestirir.

COCO YOLO `laptop`/`tv`/`cell phone` kutusu cihazın tamamını verir (taban, klavye, monitör ayağı...).
Mahremiyet için gereken yalnızca ekrandır. Ekranı görüntüden ayrıca bulmak (dörtgen/kontur analizi)
gerçek fotoğraflarda güvenilir çıkmadı (yanlış küçük dörtgen ekranı kaçırır); bu yüzden kutu şekline
ve sınıfa dayalı, kaçırmayı tercih etmeyen basit kurallar kullanılır:

- dikey (en-boy < PORTRAIT_ASPECT) `tv` kutusu aslında tablet/telefondur → kutunun tamamı. Dikey `laptop`
  kutusu ise ancak güçlü ve makul bir menteşe bulunursa dizüstü sayılır (yukarıdan çekilmiş dizüstü de dikey
  kutu verir), aksi hâlde tablettir → tamamı;
- `laptop`, klavye kutusu biliniyorsa (tespitçi hep verir): kutu ancak dizüstü karşıdan görünüyorsa, yani
  klavye kutunun altında ve genişliğinin çoğunu kaplıyorsa kesilir; klavyenin üst kenarından yukarısı hiç
  açıkta bırakılmaz. Klavye görünmüyorsa veya dizüstü yandansa cihazın tamamı alınır;
- klavye bilgisi verilmeden yatay `laptop`: ekranın alt kenarı (menteşe) görüntüden kestirilir (aşağıdaki `hinge_fraction`);
  bulunamazsa üst LAPTOP_FRACTION. Yatay `tv` (monitör): üst TV_FRACTION (kalanı çene/ayak);
  `cell phone`: tamamı;
- çok yassı/uzun kutular (monitör ayağı, kaide, klavye) ekran değildir ve atılır.

Oranlar ekranın gerçek payının biraz üstünde tutuldu: kaçırmak fazla sansürlemekten pahalıdır.
Sınır: sınıf adıyla standındaki bir tablet ile açık dizüstü ayrılamaz; tabletin alt kenarı açıkta kalabilir.
"""
import cv2
import numpy as np

from .base import Box

LAPTOP_FRACTION = 0.80
TV_FRACTION = 0.90
PORTRAIT_ASPECT = 0.9
# Menteşe araması: kutu yüksekliğinin bu bandında; tepe, taban gürültüsünün üstünde olmalı
HINGE_BAND = (0.3, 0.9)
HINGE_MIN_DENSITY = 0.2
# Dikey 'laptop' kutusu: tablet ile karışmaması için daha güçlü tepe ve ekranın en çok bu kadarı
PORTRAIT_HINGE_DENSITY = 0.4
PORTRAIT_HINGE_MAX = 0.8
HINGE_PEAK_RATIO = 0.85   # en güçlü tepenin bu oranını geçen tepelerden EN ALTTAKİ seçilir (eşitlikte ekranı kaçırmamak için).
                          # Gerçek dizüstülerde menteşe en güçlü tepeydi; klavye tuş sıraları ve dokunmatik yüzey kenarı daha zayıf
HINGE_MARGIN = 0.04       # bulunan kenarın altına bırakılan pay (kutu yüksekliğine oran)
HINGE_MAX = 0.92
# Klavye bu koşulları sağlarsa dizüstü karşıdan görünüyordur (genişlik ve kayma kutu genişliğine, üst kenar yüksekliğine oran)
FRONT_MIN_WIDTH = 0.6
FRONT_MIN_TOP = 0.35
FRONT_MAX_SHIFT = 0.15
KEYBOARD_SLACK = 0.12     # kenar araması ekranın altını klavyeden en çok bu kadar aşağıda gösterebilir
# Bundan yassı/uzun kutular ekran değildir (monitör ayağı/kaidesi, klavye)
REJECT_ASPECT = 3.2


def is_screen_like(box: Box) -> bool:
    """Çok yassı veya çok uzun kutular (ayak, kaide, klavye) ekran değildir."""
    _, _, w, h = box
    if w <= 0 or h <= 0:
        return False
    return 1 / REJECT_ASPECT <= w / h <= REJECT_ASPECT


def hinge_fraction(gray: np.ndarray, min_density: float = HINGE_MIN_DENSITY) -> float | None:
    """Dizüstü kutusunda ekranın alt kenarını (menteşe) kutu yüksekliğine oranla kestirir.

    Ekranın alt kenarı kutunun üst-orta bandında en güçlü uzun yatay kenarlardan biridir (klavye ve taban
    ise altında kalır). Yatay kenar yoğunluğu (satırdaki güçlü dikey-gradyan piksellerinin oranı) çıkarılır;
    en güçlü tepeye yakın (HINGE_PEAK_RATIO) tepelerden en alttaki + küçük pay alınır. Yeterince belirgin tepe yoksa None (oran tahminine düşülür).
    """
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return None
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1.0, w / 200))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    thr = np.percentile(gy, 85)
    if thr <= 0:
        return None
    dens = (gy > thr).mean(axis=1)
    k = max(3, (h // 80) | 1)
    dens = np.convolve(dens, np.ones(k) / k, "same")
    lo, hi = int(HINGE_BAND[0] * h), int(HINGE_BAND[1] * h)
    band = dens[lo:hi]
    if band.size == 0 or band.max() < min_density:
        return None
    row = lo + int(np.flatnonzero(band >= HINGE_PEAK_RATIO * band.max()).max())
    return min(HINGE_MAX, row / h + HINGE_MARGIN)


def _keyboard_top(box: Box, keyboards: list[Box]) -> float | None:
    """Karşıdan görünen dizüstünde klavyenin üst kenarı (kutu yüksekliğine oran); öyle bir klavye yoksa None."""
    x, y, w, h = box
    tops = []
    for kx, ky, kw, kh in keyboards:
        inside = max(0, min(kx + kw, x + w) - max(kx, x)) * max(0, min(ky + kh, y + h) - max(ky, y))
        if inside < 0.7 * kw * kh or kw < FRONT_MIN_WIDTH * w:
            continue
        top = (ky - y) / h
        if top >= FRONT_MIN_TOP and abs(kx + kw / 2 - x - w / 2) <= FRONT_MAX_SHIFT * w:
            tops.append(top)
    return max(tops) if tops else None


def find_screen(img: np.ndarray, box: Box, cls: str = "tv", keyboards: list[Box] | None = None) -> Box:
    """`box` (cihaz kutusu) içindeki ekran bölgesini (x, y, w, h) döndürür; kutu görüntüye kırpılır.

    keyboards: görüntüdeki klavye kutuları. None: bilinmiyor, yalnızca kenar aranır."""
    x0, y0, bw, bh = (int(v) for v in box)
    H, W = img.shape[:2]
    cx1, cy1, cx2, cy2 = max(0, x0), max(0, y0), min(W, x0 + bw), min(H, y0 + bh)
    if cx2 <= cx1 or cy2 <= cy1:
        return (x0, y0, bw, bh)
    x0, y0, bw, bh = cx1, cy1, cx2 - cx1, cy2 - cy1
    if cls == "cell phone":
        return (x0, y0, bw, bh)
    portrait = bw / bh < PORTRAIT_ASPECT
    frac = TV_FRACTION
    if cls == "laptop":
        gray = img[y0:y0 + bh, x0:x0 + bw]
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
        if keyboards is not None:
            top = _keyboard_top((x0, y0, bw, bh), keyboards)
            if top is None:
                return (x0, y0, bw, bh)
            frac = min(1.0, max(top + HINGE_MARGIN, min(hinge_fraction(gray) or 0.0, top + KEYBOARD_SLACK)))
        elif portrait:
            f = hinge_fraction(gray, PORTRAIT_HINGE_DENSITY)
            if f is None or f > PORTRAIT_HINGE_MAX:   # menteşe yok/çok aşağıda: tablet
                return (x0, y0, bw, bh)
            frac = f
        else:
            frac = hinge_fraction(gray) or LAPTOP_FRACTION
    elif portrait:
        return (x0, y0, bw, bh)
    return (x0, y0, bw, max(1, int(round(bh * frac))))
