"""Video / webcam akışında yüz anonimleştirme.

Her karede tespit yapmak yavaştır. Bunun yerine her `detect_every` karede bir
tespit yapılır, aradaki karelerde kutular takipçiyle (tracker) güncellenir.
Takipçi yoksa ya da kaybederse son kutular korunur (mahremiyet için güvenli taraf).
"""
import time
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .base import Box, Detector
from .boxes import clip_box, prepare_boxes
from .tracking import make_tracker

AnonymizeFn = Callable[[np.ndarray, list[Box]], np.ndarray]


class VideoAnonymizer:
    def __init__(self, detector: Detector, anonymize_fn: AnonymizeFn, detect_every: int = 5,
                 expand: float = 0.2, use_tracker: bool = True, tracker: str = "template"):
        """tracker: 'template' (hızlı, varsayılan), 'mil', 'csrt', 'kcf'. use_tracker=False takibi kapatır."""
        self.detector = detector
        self.anonymize_fn = anonymize_fn
        self.detect_every = max(1, detect_every)
        self.expand = expand
        self.tracker_kind = tracker if use_tracker else None
        self.frame_idx = 0
        self.boxes: list[Box] = []
        self.trackers: list = []

    def _detect(self, frame):
        h, w = frame.shape[:2]
        self.boxes = prepare_boxes(self.detector.detect(frame), w, h, self.expand)
        self.trackers = []
        if self.tracker_kind:
            for b in self.boxes:
                t = make_tracker(self.tracker_kind)
                t.init(frame, b)
                self.trackers.append(t)

    def _track(self, frame):
        h, w = frame.shape[:2]
        updated = []
        for t, old in zip(self.trackers, self.boxes):
            ok, b = t.update(frame)
            b = clip_box(tuple(int(v) for v in b), w, h) if ok else None
            updated.append(b if b is not None else old)  # kaybedilirse eski kutuyu koru
        self.boxes = updated

    def process(self, frame: np.ndarray) -> np.ndarray:
        if self.frame_idx % self.detect_every == 0:
            self._detect(frame)
        elif self.trackers:
            self._track(frame)
        self.frame_idx += 1
        return self.anonymize_fn(frame, self.boxes)

    def run(self, frames: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        for f in frames:
            yield self.process(f)


def read_frames(source) -> Iterator[np.ndarray]:
    """source: dosya yolu veya kamera indeksi (0 = webcam)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


MAX_FPS = 60


def frame_repeats(times_ms) -> tuple[float, list[int]] | None:
    """Değişken hızlı video (telefon kaydı) için (çıktı FPS'i, her karenin kaç kez yazılacağı).

    OpenCV yalnızca sabit hızda yazabilir; kareler olduğu gibi yazılırsa hareket yer yer hızlanır veya yavaşlar.
    Hız sabitse ya da zaman damgaları güvenilmezse None.
    """
    t = np.asarray(times_ms, dtype=np.float64)
    if len(t) < 3 or not np.isfinite(t).all():
        return None
    gaps = np.diff(t)
    typical = float(np.median(gaps))
    if gaps.min() <= 0 or np.abs(gaps - typical).max() <= max(2.0, 0.25 * typical):
        return None
    fps = round(min(MAX_FPS, 1000 / float(np.percentile(gaps, 10))), 3)
    ends = np.append(t[1:], t[-1] + typical) - t[0]
    slots = np.rint(ends * fps / 1000).astype(int)
    repeats = np.diff(slots, prepend=0)
    if repeats.sum() > 20 * len(t):  # bozuk zaman damgası dev dosya üretmesin
        return None
    return fps, repeats.tolist()


def _frame_times(path) -> list[float]:
    cap = cv2.VideoCapture(str(path))
    times = []
    try:
        while cap.grab():
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        cap.release()
    return times


def process_video(source, output: str | None, anonymizer: VideoAnonymizer, show: bool = False) -> dict:
    """Videoyu işler, isteğe bağlı olarak kaydeder/gösterir. İstatistik döner (kare sayısı, FPS).

    Kaynak (özellikle webcam/RTSP) yalnızca BİR kez açılır; FPS ve kareler aynı oturumdan okunur.
    Yalnızca dosyadan dosyaya çevirirken önce kare zamanları okunur (bkz. frame_repeats)."""
    is_file = output and not isinstance(source, int) and Path(source).is_file()
    timing = frame_repeats(_frame_times(source)) if is_file else None
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Video açılamadı: {source}")
    fps_in = timing[0] if timing else cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    n, t0 = 0, time.perf_counter()
    try:
        def frames():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame

        for out in anonymizer.run(frames()):
            if output and writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            if writer:
                for _ in range(timing[1][n] if timing and n < len(timing[1]) else 1):
                    writer.write(out)
            if show:
                cv2.imshow("Anonim", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t0
    return {"frames": n, "seconds": elapsed, "fps": n / elapsed if elapsed > 0 else 0.0}
