import numpy as np

from anonymize import anonymize
from detection.base import Detector
from detection.video import VideoAnonymizer


class CountingDetector(Detector):
    def __init__(self):
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        return [(20, 20, 30, 30)]


def frames(n=10):
    rng = np.random.default_rng(0)
    for _ in range(n):
        yield rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)


def test_detects_every_n_frames_and_keeps_boxes():
    det = CountingDetector()
    va = VideoAnonymizer(det, lambda im, b: anonymize(im, b, "mosaic", 8),
                         detect_every=5, use_tracker=False)
    outs = list(va.run(frames(10)))
    assert det.calls == 2
    assert len(outs) == 10
    assert va.boxes  # takipçisiz modda kutular korunur


def test_region_is_anonymized():
    va = VideoAnonymizer(CountingDetector(), lambda im, b: anonymize(im, b, "mosaic", 8),
                         detect_every=1, use_tracker=False)
    f = next(frames(1))
    out = va.process(f)
    assert not (out[20:50, 20:50] == f[20:50, 20:50]).all()
    assert (out[70:, 70:] == f[70:, 70:]).all()


def test_with_tracker_runs():
    va = VideoAnonymizer(CountingDetector(), lambda im, b: anonymize(im, b, "mosaic", 8),
                         detect_every=3, use_tracker=True)
    assert len(list(va.run(frames(6)))) == 6
