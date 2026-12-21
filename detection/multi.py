"""Birden çok tespitçinin kutularını birleştirir (ör. yüz + açık bilgisayar)."""
import numpy as np

from .base import Box, Detector


class MultiDetector(Detector):
    name = "multi"

    def __init__(self, *detectors: Detector):
        if not detectors:
            raise ValueError("En az bir tespitçi gerekli.")
        self.detectors = detectors
        self.name = "+".join(d.name for d in detectors)

    def detect(self, img: np.ndarray) -> list[Box]:
        boxes: list[Box] = []
        for d in self.detectors:
            boxes.extend(d.detect(img))
        return boxes
