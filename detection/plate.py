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


class PlateDetector(Detector):
    name = "plate"

    def __init__(self, work_width: int = 1024, scales=(1.0, 0.6), min_aspect: float = 2.0,
                 max_aspect: float = 7.0, min_chars: int = 4, max_area_ratio: float = 0.15):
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
        return merge_overlapping(found, iou_threshold=0.3)


class CombinedDetector(Detector):
    """Birden fazla tespitçinin kutularını birleştirir (örn. yüz + plaka)."""

    def __init__(self, *detectors: Detector):
        self.detectors = detectors
        self.name = "+".join(d.name for d in detectors)

    def detect(self, img: np.ndarray) -> list[Box]:
        return [b for d in self.detectors for b in d.detect(img)]
