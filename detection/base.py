"""Tüm tespitçilerin ortak arayüzü.

Bir tespitçi BGR görüntü alır ve (x, y, w, h) kutularının listesini döndürür.
Bu format anonymize.anonymize(img, boxes, ...) ile birebir uyumludur.
"""
from abc import ABC, abstractmethod

import numpy as np

Box = tuple[int, int, int, int]


class Detector(ABC):
    name = "base"

    @abstractmethod
    def detect(self, img: np.ndarray) -> list[Box]:
        ...

    def __call__(self, img: np.ndarray) -> list[Box]:
        return self.detect(img)
