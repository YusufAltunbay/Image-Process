import numpy as np

from detection.base import Detector
from evaluation.detection_metrics import evaluate_detector, match_boxes, match_with_ignore, measure_fps


def test_match_with_ignore():
    gt = [(0, 0, 10, 10), (50, 50, 10, 10)]
    ignore = [(80, 80, 6, 6)]
    pred = [(0, 0, 10, 10), (80, 80, 6, 6), (150, 150, 10, 10)]
    found, fp = match_with_ignore(pred, gt, ignore)
    assert found == [True, False]
    assert fp == 1  # yok sayılan kutuyla eşleşen tespit FP sayılmaz


def test_match_boxes():
    gt = [(0, 0, 10, 10), (50, 50, 10, 10)]
    pred = [(1, 1, 10, 10), (80, 80, 10, 10)]
    assert match_boxes(pred, gt) == (1, 1, 1)
    assert match_boxes([], gt) == (0, 0, 2)


class FixedDetector(Detector):
    name = "fixed"

    def detect(self, img):
        return [(0, 0, 10, 10)]


def test_evaluate_detector():
    img = np.zeros((20, 20, 3), np.uint8)
    r = evaluate_detector(FixedDetector(), [(img, [(0, 0, 10, 10)]), (img, [(10, 10, 5, 5)])])
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 1
    assert r["precision"] == 0.5 and r["recall"] == 0.5


def test_measure_fps():
    frames = [np.zeros((10, 10), np.uint8)] * 5
    assert measure_fps(lambda f: f.sum(), frames) > 0
