"""Video / webcam akışında yüz anonimleştirme.

Her karede tespit yapmak yavaştır. Bunun yerine her `detect_every` karede bir
tespit yapılır, aradaki karelerde kutular takipçiyle (tracker) güncellenir.
Takipçi yoksa ya da kaybederse son kutular korunur (mahremiyet için güvenli taraf).
"""
import time
from typing import Callable, Iterator

import cv2
import numpy as np

from .base import Box, Detector
from .boxes import clip_box, prepare_boxes

AnonymizeFn = Callable[[np.ndarray, list[Box]], np.ndarray]


def _make_tracker():
    for name in ("TrackerCSRT_create", "TrackerKCF_create"):
        if hasattr(cv2, name):
            return getattr(cv2, name)()
    if hasattr(cv2, "TrackerMIL"):
        return cv2.TrackerMIL.create()
    return None


class VideoAnonymizer:
    def __init__(self, detector: Detector, anonymize_fn: AnonymizeFn, detect_every: int = 5,
                 expand: float = 0.2, use_tracker: bool = True):
        self.detector = detector
        self.anonymize_fn = anonymize_fn
        self.detect_every = max(1, detect_every)
        self.expand = expand
        self.use_tracker = use_tracker
        self.frame_idx = 0
        self.boxes: list[Box] = []
        self.trackers: list = []

    def _detect(self, frame):
        h, w = frame.shape[:2]
        self.boxes = prepare_boxes(self.detector.detect(frame), w, h, self.expand)
        self.trackers = []
        if self.use_tracker:
            for b in self.boxes:
                t = _make_tracker()
                if t is None:
                    self.trackers = []
                    break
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


def process_video(source, output: str | None, anonymizer: VideoAnonymizer, show: bool = False) -> dict:
    """Videoyu işler, isteğe bağlı olarak kaydeder/gösterir. İstatistik döner (kare sayısı, FPS)."""
    cap = cv2.VideoCapture(source)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    writer = None
    n, t0 = 0, time.perf_counter()
    for out in anonymizer.run(read_frames(source)):
        if output and writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        if writer:
            writer.write(out)
        if show:
            cv2.imshow("Anonim", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t0
    return {"frames": n, "seconds": elapsed, "fps": n / elapsed if elapsed > 0 else 0.0}
