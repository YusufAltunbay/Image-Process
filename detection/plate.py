"""Klasik görüntü işleme ile plaka tespiti (eğitim/model gerektirmez).

Adımlar (her biri ders konusudur):
1. Gri seviye + bilateral filtre: kenarları koruyarak gürültüyü azaltır.
2. Black-hat morfolojisi: açık zemin üzerindeki koyu, küçük yapıları (plaka karakterleri) öne çıkarır.
3. Yatay Sobel gradyanı: karakterlerin dikey kenarları güçlü yatay gradyan üretir.
4. Yatay kapama (closing): yan yana karakterleri tek bir dikdörtgen lekeye birleştirir.
5. Otsu eşikleme + açık-bölge maskesi: plaka zemini açık renklidir.
6. Kontur → dikdörtgen; en-boy oranı ve boyut filtresi (TR plakası 52x11 cm ≈ 4.7).
7. Doğrulama: aday bölgede karakter boyunda en az `min_chars` bağlı bileşen olmalı.

Birden fazla ölçekte çalışır (yakın/uzak plakalar). Kutu (x, y, w, h) döner; anonymize() ile uyumlu.
Sınırlama: öğrenmeye dayalı bir tespitçiye göre yanlış pozitif (tabela, yazı) ve kaçırma (eğik, kirli,
çok küçük plaka) daha fazladır. Mahremiyet açısından yanlış pozitif kabul edilebilir: fazladan bir
bölge sansürlenir.
"""
import cv2
import numpy as np

from .base import Box, Detector
from .boxes import merge_overlapping


def _otsu_separation(roi: np.ndarray) -> float:
    """Otsu ile ikiye ayrılan tonların ayrışması: (açık ort - koyu ort) / ortalama sınıf std.
    Plakada koyu yazı ile açık zemin net ayrılır (yüksek değer); dokularda tonlar iç içedir."""
    t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    r = roi.astype(np.float64)
    dark, light = r[r <= t], r[r > t]
    if dark.size == 0 or light.size == 0:
        return 0.0
    return float((light.mean() - dark.mean()) / np.sqrt((dark.var() + light.var()) / 2 + 1.0))


class PlateDetector(Detector):
    name = "plate"

    def __init__(self, work_width: int = 1024, scales=(1.0, 0.6), min_aspect: float = 2.0,
                 max_aspect: float = 7.0, min_chars: int = 4, max_area_ratio: float = 0.15,
                 char_grouping: bool = True, group_min_chars: int = 5, max_width_cv: float = 0.25,
                 min_separation: float = 3.4):
        self.min_separation = min_separation
        self.char_grouping = char_grouping
        self.group_min_chars = group_min_chars
        self.max_width_cv = max_width_cv
        self.work_width = work_width
        self.scales = scales
        self.min_aspect, self.max_aspect = min_aspect, max_aspect
        self.min_chars = min_chars
        self.max_area_ratio = max_area_ratio

    # ------------------------------------------------------------ aday bulma
    def _candidates(self, gray: np.ndarray) -> list[Box]:
        H, W = gray.shape
        k = max(3, W // 80)  # çekirdek boyutları görüntü genişliğine göre
        smooth = cv2.bilateralFilter(gray, 9, 50, 50)
        blackhat = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k * 2 + 1, k)))
        grad = np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
        grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        grad = cv2.GaussianBlur(grad, (5, 5), 0)
        grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k * 3, max(3, k // 2))))
        _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.dilate(cv2.erode(th, None, iterations=1), None, iterations=2)
        # plaka zemini açık renk: açık bölgelerle kesişim
        light = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        _, light = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.bitwise_and(th, light)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, max(3, k // 2))))

        boxes = []
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if h < 8 or w < 30 or w * h > self.max_area_ratio * W * H:
                continue
            if not (self.min_aspect <= w / h <= self.max_aspect):
                continue
            boxes.append((x, y, w, h))
        return boxes

    # ------------------------------------------------------------ doğrulama
    def _count_chars(self, gray_roi: np.ndarray) -> int:
        """Aday bölgede plaka karakterine benzeyen bağlı bileşen sayısı.

        Karakter adayı: koyu, dikey, bölge yüksekliğinin %30-95'i boyunda. Ardından plaka
        düzeni aranır: karakterler aynı satırda (dikey merkezleri yakın) ve benzer boyda
        olmalıdır. Bu, çim/saç gibi düzensiz dokuları eler.
        """
        h, w = gray_roi.shape
        if h < 8 or w < 30 or float(gray_roi.std()) < 25:  # düşük kontrast: plaka değil
            return 0
        _, bw = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        chars = []
        for i in range(1, n):
            cx, cy, cw, ch, area = stats[i]
            if 0.3 * h <= ch <= 0.95 * h and 0.02 * w <= cw <= 0.2 * w and ch > cw * 0.8 and area > 0.15 * cw * ch:
                chars.append((cy + ch / 2, ch))
        if len(chars) < self.min_chars:
            return len(chars)
        mids, heights = np.array(chars).T
        med_h, med_mid = np.median(heights), np.median(mids)
        aligned = (np.abs(heights - med_h) <= 0.25 * med_h) & (np.abs(mids - med_mid) <= 0.2 * med_h)
        return int(aligned.sum())

    # ------------------------------------------------------------ yol 2: karakter gruplama
    def _char_groups(self, gray: np.ndarray) -> list[Box]:
        """Önce tek tek karakter adaylarını bulur, sonra benzer boyda ve yan yana olanları zincirler.

        Morfolojik yola göre eğik plakalara, geniş karakter boşluklarına (yakın çekim) ve
        iki satırlı plakalara daha dayanıklıdır. Koyu-üstü-açık yazı arar; açık-üstü-koyu için
        görüntü tersine çevrilip yeniden çağrılır.
        """
        H, W = gray.shape
        block = max(15, (W // 40) | 1)  # adaptif eşik penceresi
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15)
        n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        comps = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if 10 <= h <= H / 4 and 0.8 <= h / max(w, 1) <= 6.0 and 0.15 <= area / (w * h) <= 0.85:
                comps.append((x, y, w, h, area))
        if len(comps) < self.min_chars or len(comps) > 3000:
            return []
        comps.sort()
        parent = list(range(len(comps)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, (xi, yi, wi, hi, _) in enumerate(comps):
            for j in range(i + 1, len(comps)):
                xj, yj, wj, hj, _ = comps[j]
                gap = xj - (xi + wi)
                if gap > 1.6 * max(hi, hj):
                    break  # x'e göre sıralı: sonrakiler daha uzakta
                if gap < -0.3 * min(wi, wj):
                    continue  # üst üste binen bileşenler
                if abs(hi - hj) > 0.3 * max(hi, hj):
                    continue
                if abs((yi + hi / 2) - (yj + hj / 2)) > 0.5 * max(hi, hj):
                    continue
                parent[find(i)] = find(j)

        groups: dict[int, list] = {}
        for i, c in enumerate(comps):
            groups.setdefault(find(i), []).append(c)
        rows = []
        for g in groups.values():
            if not (self.min_chars <= len(g) <= 10):
                continue
            rows.append(np.array(g, dtype=float))

        def uniform_width(g):
            # Plaka yazı tipinde karakter genişlikleri birbirine yakındır; pencere, korkuluk, tabela
            # gibi yanlış adaylarda genişlik çok değişkendir (10 araç fotoğrafı + WIDER'da ölçüldü:
            # plaka medyan 0.09, diğer 0.32). Kısa satırlarda ikili birleştikten sonra bakılır.
            return g[:, 2].std() / g[:, 2].mean() <= self.max_width_cv

        # Tam satırlar (>= group_min_chars) doğrudan aday; kısa satırlar (örn. 4 karakter) ancak
        # hemen altında/üstünde benzer bir satır varsa iki satırlı plaka olarak aday olur.
        cands = [g for g in rows if len(g) >= self.group_min_chars and uniform_width(g)]
        short = [g for g in rows if len(g) < self.group_min_chars]
        for a in range(len(short)):
            for b in range(a + 1, len(short)):
                top, bot = sorted((short[a], short[b]), key=lambda g: g[:, 1].min())
                ht, hb = np.median(top[:, 3]), np.median(bot[:, 3])
                if abs(ht - hb) > 0.3 * max(ht, hb):
                    continue
                tx1, tx2 = top[:, 0].min(), (top[:, 0] + top[:, 2]).max()
                bx1, bx2 = bot[:, 0].min(), (bot[:, 0] + bot[:, 2]).max()
                overlap = min(tx2, bx2) - max(tx1, bx1)
                vgap = bot[:, 1].min() - (top[:, 1] + top[:, 3]).max()
                if overlap >= 0.5 * min(tx2 - tx1, bx2 - bx1) and -0.2 * ht <= vgap <= 1.0 * ht:
                    pair = np.vstack([top, bot])
                    if uniform_width(pair):
                        cands.append(pair)

        boxes = []
        for g in cands:
            x1, y1 = int(g[:, 0].min()), int(g[:, 1].min())
            x2, y2 = int((g[:, 0] + g[:, 2]).max()), int((g[:, 1] + g[:, 3]).max())
            ch = float(np.median(g[:, 3]))
            if (x2 - x1) < 2.5 * ch:  # birkaç karakter yan yana olmalı
                continue
            # plaka çerçevesini (TR şeridi, kenar) de kapsayacak pay
            px, py = int(0.6 * ch), int(0.35 * ch)
            bx1, by1 = max(0, x1 - px), max(0, y1 - py)
            bx2, by2 = min(W, x2 + px), min(H, y2 + py)
            # zemin karakterlerden belirgin açık olmalı
            roi, ink = gray[by1:by2, bx1:bx2], bw[by1:by2, bx1:bx2] > 0
            if ink.all() or not ink.any() or roi[~ink].mean() - roi[ink].mean() < 40:
                continue
            # Yazı ile zemin iki net tona ayrılmalı (doku/çim/kalabalıkta tonlar karışıktır)
            if _otsu_separation(roi) < self.min_separation:
                continue
            boxes.append((bx1, by1, bx2 - bx1, by2 - by1))
        return boxes

    def detect(self, img: np.ndarray) -> list[Box]:
        gray0 = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H0, W0 = gray0.shape
        base = min(1.0, self.work_width / W0)
        found: list[Box] = []
        for s in self.scales:
            f = base * s
            gray = cv2.resize(gray0, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f != 1.0 else gray0
            for (x, y, w, h) in self._candidates(gray):
                if self._count_chars(gray[y:y + h, x:x + w]) >= self.min_chars:
                    found.append(tuple(int(round(v / f)) for v in (x, y, w, h)))
            if self.char_grouping:
                for g in (gray, 255 - gray):  # koyu yazı / açık yazı
                    found += [tuple(int(round(v / f)) for v in b) for b in self._char_groups(g)]
        return merge_overlapping(found, iou_threshold=0.2)


class CombinedDetector(Detector):
    """Birden fazla tespitçinin kutularını birleştirir (örn. yüz + plaka)."""

    def __init__(self, *detectors: Detector):
        self.detectors = detectors
        self.name = "+".join(d.name for d in detectors)

    def detect(self, img: np.ndarray) -> list[Box]:
        return [b for d in self.detectors for b in d.detect(img)]
