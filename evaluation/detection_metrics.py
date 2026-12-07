"""Tespit başarısı (precision / recall / F1) ve hız (FPS) ölçümü.

Mahremiyet açısından en kritik metrik RECALL'dur: kaçırılan her yüz
anonimleştirilmeden kalır.
"""
import time
from typing import Iterable

import numpy as np

from detection.base import Box, Detector
from detection.boxes import iou


def match_boxes(pred: list[Box], gt: list[Box], iou_threshold: float = 0.5) -> tuple[int, int, int]:
    """Açgözlü eşleştirme. (TP, FP, FN) döner."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g = set(), set()
    for score, i, j in pairs:
        if score < iou_threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    tp = len(used_p)
    return tp, len(pred) - tp, len(gt) - tp


def match_with_ignore(pred: list[Box], gt: list[Box], ignore: list[Box],
                      iou_threshold: float = 0.5) -> tuple[list[bool], int]:
    """Açgözlü eşleştirme, yok sayılan kutularla.

    Dönen: (her gerçek kutu için bulundu mu listesi, yanlış pozitif sayısı).
    Bir gerçek kutuyla eşleşmeyen ama yok sayılan bir kutuyla örtüşen tespit
    yanlış pozitif sayılmaz.
    """
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, found = set(), [False] * len(gt)
    for score, i, j in pairs:
        if score < iou_threshold:
            break
        if i not in used_p and not found[j]:
            used_p.add(i)
            found[j] = True
    fp = sum(1 for i, p in enumerate(pred)
             if i not in used_p and not any(iou(p, g) >= iou_threshold for g in ignore))
    return found, fp


def evaluate_detector(detector: Detector, samples: Iterable[tuple[np.ndarray, list[Box]]],
                      iou_threshold: float = 0.5) -> dict:
    """samples: (görüntü, gerçek kutular) çiftleri. Precision, recall, F1 ve FPS döner."""
    tp = fp = fn = n = 0
    elapsed = 0.0
    for img, gt in samples:
        t0 = time.perf_counter()
        pred = detector.detect(img)
        elapsed += time.perf_counter() - t0
        a, b, c = match_boxes(pred, gt, iou_threshold)
        tp, fp, fn, n = tp + a, fp + b, fn + c, n + 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"detector": detector.name, "images": n, "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "fps": n / elapsed if elapsed > 0 else 0.0}


def measure_fps(fn, frames: list[np.ndarray], warmup: int = 3) -> float:
    """Herhangi bir kare işleme fonksiyonunun ortalama FPS'i."""
    for f in frames[:warmup]:
        fn(f)
    t0 = time.perf_counter()
    for f in frames:
        fn(f)
    elapsed = time.perf_counter() - t0
    return len(frames) / elapsed if elapsed > 0 else 0.0
