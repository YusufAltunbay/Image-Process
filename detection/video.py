"""Video / webcam akışında yüz anonimleştirme.

Her karede tespit yapmak yavaştır. Bunun yerine her `detect_every` karede bir
tespit yapılır, aradaki karelerde kutular takipçiyle (tracker) güncellenir.
Takipçi yoksa ya da kaybederse son kutular korunur (mahremiyet için güvenli taraf).

Video dosyasında (`lookahead`) kareler bir sonraki tespite kadar bekletilir: yeni bulunan yüz, aradaki karelerde
geriye doğru da takip edilip kapatılır. Yoksa iki tespit arasında görüntüye giren yüz birkaç kare açıkta kalır.

Plaka ve ekran modelleri yüz aramasından çok yavaştır; `slow_detector` olarak verilirlerse görüntü sakinken daha seyrek çalışırlar;
görüntü değişince ya da takip zayıflayınca hemen yeniden aranır.
"""
import time
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .base import Box, Detector
from .boxes import clip_box, iou, prepare_boxes
from .tracking import make_tracker

SLOW_ROUNDS = 3        # yavaş tespitçi en çok bu kadar tespitte bir çalışır
SLOW_MAX_FRAMES = 15   # ve bu kadar kareden seyrek çalışmaz (bekleyen kareler bellekte durur)
SURE_TRACK = 0.7       # takip benzerliği bunun altına inerse (hızlı hareket, yakınlaşma) sırası beklenmeden aranır
CALM_CHANGE = 10       # son aramadan beri ortalama piksel farkı (0-255) bunu geçerse görüntü sakin değildir

AnonymizeFn = Callable[[np.ndarray, list[Box]], np.ndarray]


def _thumb(frame) -> np.ndarray:
    return cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


class VideoAnonymizer:
    def __init__(self, detector: Detector, anonymize_fn: AnonymizeFn, detect_every: int = 5,
                 expand: float = 0.2, use_tracker: bool = True, tracker: str = "template",
                 slow_detector: Detector | None = None):
        """tracker: 'template' (hızlı, varsayılan), 'mil', 'csrt', 'kcf'. use_tracker=False takibi kapatır."""
        self.detector = detector
        self.anonymize_fn = anonymize_fn
        self.detect_every = max(1, detect_every)
        self.expand = expand
        self.tracker_kind = tracker if use_tracker else None
        self.frame_idx = 0
        self.boxes: list[Box] = []
        self.trackers: list = []
        self.slow_detector = slow_detector
        self.slow_every = self.detect_every * max(1, min(SLOW_ROUNDS, SLOW_MAX_FRAMES // self.detect_every))
        self._next_slow, self.slow_ran = 0, True
        self.fast_count = 0  # boxes içinde ilk bu kadarı hızlı tespitçinin, kalanı yavaşın

    def _slow_due(self, frame) -> bool:
        """Yavaş tespitçinin sırası geldi mi? Gelmediyse kutularını bu kareye taşır; görüntü değiştiyse
        ya da takip zayıfladıysa sırasını beklemez."""
        if self.slow_detector is None or self.frame_idx >= self._next_slow or not self.tracker_kind:
            return True
        self._track(frame)
        return np.abs(_thumb(frame) - self._last_slow).mean() > CALM_CHANGE or any(getattr(t, "score", 1.0) < SURE_TRACK for t in self.trackers[self.fast_count:])

    def _detect(self, frame):
        h, w = frame.shape[:2]
        kept, kept_trackers = [], []
        self.slow_ran = self._slow_due(frame)
        if self.slow_ran:
            self._next_slow = self.frame_idx + self.slow_every
            self._last_slow = _thumb(frame) if self.slow_detector else None
        else:  # yavaş tespitçinin kutuları bu karede yalnızca takip edilir
            kept, kept_trackers = self.boxes[self.fast_count:], self.trackers[self.fast_count:]
        fast = prepare_boxes(self.detector.detect(frame), w, h, self.expand)
        slow = prepare_boxes(self.slow_detector.detect(frame), w, h, self.expand) \
            if self.slow_detector and self.slow_ran else []
        self.fast_count = len(fast)
        self.boxes = fast + slow + kept
        self.trackers = []
        if self.tracker_kind:
            for b in fast + slow:
                t = make_tracker(self.tracker_kind)
                t.init(frame, b)
                self.trackers.append(t)
            self.trackers += kept_trackers

    def _track(self, frame):
        if not self.trackers:
            return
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

    def run(self, frames: Iterator[np.ndarray], lookahead: bool = False) -> Iterator[np.ndarray]:
        """lookahead: kareleri bir sonraki tespite kadar bekletip geriye doğru da kapatır (canlı kaynakta kullanmayın)."""
        if not lookahead:
            for f in frames:
                yield self.process(f)
            return
        waiting: list[tuple[np.ndarray, list[Box]]] = []
        for f in frames:
            if self.frame_idx % self.detect_every == 0:
                self._detect(f)
                self._fill_back(waiting[-self.detect_every:], f, self.boxes[:self.fast_count])
                if self.slow_ran:
                    self._fill_back(waiting, f, self.boxes[self.fast_count:])
                    for g, boxes in waiting:
                        yield self.anonymize_fn(g, boxes)
                    waiting = []
            elif self.trackers:
                self._track(f)
            self.frame_idx += 1
            waiting.append((f, list(self.boxes)))
        for g, boxes in waiting:
            yield self.anonymize_fn(g, boxes)

    def _fill_back(self, waiting, frame, new):
        """Bekleyen karelerde henüz kapatılmamış yeni kutuları geriye doğru takip edip o karelere ekler."""
        if not waiting:
            return
        h, w = frame.shape[:2]
        for box in new:
            if any(iou(box, b) > 0.5 for b in waiting[-1][1]):
                continue
            tracker = make_tracker(self.tracker_kind) if self.tracker_kind else None
            if tracker:
                tracker.init(frame, box)
            for g, boxes in reversed(waiting):
                if tracker:
                    ok, b = tracker.update(g)
                    box = (clip_box(tuple(int(v) for v in b), w, h) if ok else None) or box
                boxes.append(box)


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
    is_file = not isinstance(source, int) and Path(source).is_file()
    timing = frame_repeats(_frame_times(source)) if is_file and output else None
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

        for out in anonymizer.run(frames(), lookahead=is_file):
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
