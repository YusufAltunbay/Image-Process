"""Hafif takipçiler.

TemplateTracker: Tespit edilen kutunun gri seviye şablonunu saklar ve sonraki
karede yalnızca kutunun çevresindeki küçük bir arama penceresinde normalize
çapraz korelasyon (cv2.matchTemplate, TM_CCOEFF_NORMED) ile arar. Hız için
şablon ve pencere `scale` oranında küçültülür. OpenCV'nin MIL takipçisinden
çok daha hızlıdır; aradaki karelerde (detect_every) yeterince doğrudur.
"""
import cv2
import numpy as np


class TemplateTracker:
    def __init__(self, search_margin: float = 0.5, scale: float = 0.5, min_score: float = 0.4):
        self.search_margin = search_margin
        self.scale = scale
        self.min_score = min_score
        self.box = None
        self.template = None
        self.score = 1.0  # son karedeki benzerlik (0-1)

    def _gray_small(self, img):
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return g

    def init(self, frame: np.ndarray, box):
        self.box = tuple(int(v) for v in box)
        g = self._gray_small(frame)
        x, y, w, h = (int(round(v * self.scale)) for v in self.box)
        self.template = g[y:y + h, x:x + w].copy()

    def update(self, frame: np.ndarray):
        self.score = 0.0
        if self.template is None or self.template.size == 0:
            return False, self.box
        g = self._gray_small(frame)
        H, W = g.shape[:2]
        th, tw = self.template.shape[:2]
        x, y = int(round(self.box[0] * self.scale)), int(round(self.box[1] * self.scale))
        mx, my = int(tw * self.search_margin) + 1, int(th * self.search_margin) + 1
        x1, y1 = max(0, x - mx), max(0, y - my)
        x2, y2 = min(W, x + tw + mx), min(H, y + th + my)
        window = g[y1:y2, x1:x2]
        if window.shape[0] < th or window.shape[1] < tw:
            return False, self.box
        res = cv2.matchTemplate(window, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        self.score = float(score)
        if score < self.min_score:
            return False, self.box
        nx, ny = (x1 + loc[0]) / self.scale, (y1 + loc[1]) / self.scale
        self.box = (int(round(nx)), int(round(ny)), self.box[2], self.box[3])
        return True, self.box


def make_tracker(kind: str = "template"):
    """kind: 'template' (hızlı, varsayılan), 'mil' (OpenCV, yavaş), 'csrt'/'kcf' (contrib varsa)."""
    if kind == "template":
        return TemplateTracker()
    if kind == "csrt" and hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if kind == "kcf" and hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    if kind == "mil" and hasattr(cv2, "TrackerMIL"):
        return cv2.TrackerMIL.create()
    raise ValueError(f"Takipçi kullanılamıyor: {kind}")
