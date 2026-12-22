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


# ---- değişken hızlı video
def test_frame_repeats_only_for_variable_rate():
    from detection.video import frame_repeats
    assert frame_repeats([i * 40 for i in range(50)]) is None
    assert frame_repeats([round(i * 1000 / 30) for i in range(50)]) is None      # 33/34 ms yuvarlaması
    assert frame_repeats([0, 40]) is None and frame_repeats([0, 40, 40, 80]) is None
    assert frame_repeats([0, 33, 66, 10**8]) is None                             # bozuk damga
    fps, rep = frame_repeats([i * 50 for i in range(20)] + [1000 + i * 100 for i in range(10)])
    assert fps == 20 and rep[:19] == [1] * 19 and rep[20:] == [2] * 9 + [1]
    fps, rep = frame_repeats([i * 5 for i in range(100)] + [500 + i * 100 for i in range(5)])
    assert fps == 60 and 0 in rep                                                # 60 FPS üstü: kare atlanır


def test_variable_rate_video_keeps_its_timing(tmp_path):
    import shutil
    import subprocess

    import cv2
    import pytest

    from detection.video import process_video
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg yok")
    # 20 kare 20 FPS + 20 kare 5 FPS; her karenin parlaklığı sıra numarasıdır
    src, dst = tmp_path / "v.mp4", tmp_path / "o.mp4"
    raw = b"".join(np.full((64, 64, 3), 10 + 6 * i, np.uint8).tobytes() for i in range(40))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "64x64", "-r", "20", "-i", "-",
                    "-vf", "setpts='if(lt(N,20),N/20,1+(N-20)/5)/TB'", "-fps_mode", "vfr", "-c:v", "libx264", "-qp", "0",
                    str(src)], input=raw, check=True)
    va = VideoAnonymizer(CountingDetector(), lambda im, b: im, use_tracker=False)
    assert process_video(str(src), str(dst), va)["frames"] == 40
    cap = cv2.VideoCapture(str(dst))
    fps, level = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        level.append(f.mean())
    assert abs(fps - 20) < 0.5 and abs(len(level) / fps - 5) < 0.25
    for second, frame in ((0.5, 10), (1.1, 20), (3.1, 30)):                      # aynı anda aynı kare görünür
        assert abs(level[round(second * fps)] - (10 + 6 * frame)) < 5


# ---- iki tespit arasında giren yüz (lookahead)
class PatternDetector(Detector):
    """Desenli kareyi yalnızca tamamı görünüyorsa bulur."""

    def detect(self, img):
        ys, xs = np.nonzero(img[..., 2] > 100)
        return [(int(xs.min()), int(ys.min()), 30, 30)] if len(xs) and xs.max() - xs.min() == 29 else []


def _entering(n=12, first=3, speed=4):
    """`first` karesinde beliren ve sağa kayan 30x30 desen."""
    patch = np.random.default_rng(3).integers(101, 256, (30, 30, 3), dtype=np.uint8)
    out = []
    for i in range(n):
        f = np.zeros((100, 160, 3), np.uint8)
        if i >= first:
            f[40:70, 20 + speed * i:50 + speed * i] = patch
        out.append(f)
    return out


def _visible(lookahead, tracker=True, **kw):
    va = VideoAnonymizer(PatternDetector(), lambda im, b: _blacken(im, b), detect_every=5, expand=0.0, use_tracker=tracker)
    outs = list(va.run(iter(_entering(**kw)), lookahead=lookahead))
    return [int((o > 100).any(axis=2).sum()) for o in outs]


def _blacken(im, boxes):
    out = im.copy()
    for x, y, w, h in boxes:
        out[y:y + h, x:x + w] = 0
    return out


def test_lookahead_covers_face_before_its_first_detection():
    assert _visible(False)[3:5] == [900, 900]                # 5. karedeki tespite kadar açıkta
    assert max(_visible(True)) == 0


def test_lookahead_keeps_frames_order_and_count():
    seen = []
    va = VideoAnonymizer(CountingDetector(), lambda im, b: seen.append(int(im[0, 0, 0])) or im, detect_every=5)
    for n in (0, 1, 5, 12):
        seen.clear()
        va.frame_idx = 0
        assert len(list(va.run((np.full((90, 90, 3), i, np.uint8) for i in range(n)), lookahead=True))) == n
        assert seen == list(range(n))


def test_lookahead_without_tracker_still_covers():
    assert max(_visible(True, tracker=False, speed=0)) == 0


def test_only_files_wait_for_later_frames(tmp_path, monkeypatch):
    import cv2

    from detection import video
    used = []
    va = VideoAnonymizer(CountingDetector(), lambda im, b: im)
    monkeypatch.setattr(va, "run", lambda frames, lookahead: used.append(lookahead) or iter(()))
    f = tmp_path / "a.mp4"
    w = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()
    video.process_video(str(f), None, va)
    real = cv2.VideoCapture
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda s: real(str(f)))
    video.process_video(0, None, va)                         # kamera: gecikme olmasın
    video.process_video("rtsp://kamera", None, va)
    assert used == [True, False, False]


# ---- yavaş tespitçi (plaka, ekran) daha seyrek çalışır
class Recorder(Detector):
    def __init__(self, box):
        self.box, self.at = box, []

    def detect(self, img):
        self.at.append(int(img[0, 0, 0]))
        return [self.box]


def _numbered(n):
    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    for i in range(n):
        f = base.copy()
        f[0, 0] = i
        yield f


def test_slow_detector_runs_less_often_and_its_boxes_stay():
    for every, expected in ((1, 3), (5, 15), (7, 14), (10, 10), (30, 30)):
        fast, slow, seen = Recorder((5, 5, 20, 20)), Recorder((60, 60, 20, 20)), []
        va = VideoAnonymizer(fast, lambda im, b: seen.append(sorted(b)) or im, detect_every=every, expand=0.0, slow_detector=slow)
        assert len(list(va.run(_numbered(31), lookahead=True))) == 31
        assert fast.at == list(range(0, 31, every)) and slow.at == list(range(0, 31, expected))
        near = lambda a, b: max(abs(p - q) for p, q in zip(a, b)) <= 2                 # takip yarı boyutta arar  # noqa: E731
        assert all(len(b) == 2 and near(b[0], (5, 5, 20, 20)) and near(b[1], (60, 60, 20, 20)) for b in seen)


def test_new_object_is_covered_back_to_its_first_frame_with_slow_detector():
    for first in (1, 4, 6, 14):                                           # 15. karedeki aramaya kadar bekler
        out = []
        va = VideoAnonymizer(EmptyDetector(), _blacken, detect_every=5, expand=0.0, slow_detector=PatternDetector())
        for o in va.run(iter(_entering(n=20, first=first, speed=2)), lookahead=True):
            out.append(int((o > 100).any(axis=2).sum()))
        assert len(out) == 20 and max(out) == 0


class EmptyDetector(Detector):
    def detect(self, img):
        return []


def test_slow_detector_error_stops_the_video():
    import pytest

    class Broken(Detector):
        def detect(self, img):
            raise RuntimeError("model bozuk")
    va = VideoAnonymizer(EmptyDetector(), lambda im, b: im, slow_detector=Broken())
    with pytest.raises(RuntimeError, match="bozuk"):
        list(va.run(_numbered(3), lookahead=True))


def test_slow_detector_does_not_wait_when_the_picture_changes():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 120, (100, 100, 3), dtype=np.uint8), rng.integers(100, 256, (100, 100, 3), dtype=np.uint8)

    def scene(cut):
        for i in range(31):
            f = (a if i < cut else b).copy()
            f[0, 0] = i
            yield f
    slow = Recorder((60, 60, 20, 20))
    va = VideoAnonymizer(EmptyDetector(), lambda im, x: im, detect_every=5, slow_detector=slow)
    list(va.run(scene(18), lookahead=True))
    assert slow.at == [0, 15, 20]                             # sahne 18'de değişti, sıradaki 30'u beklemedi
    assert va.slow_every == 15


def test_slow_detector_runs_every_time_without_tracker():
    slow = Recorder((60, 60, 20, 20))
    va = VideoAnonymizer(EmptyDetector(), lambda im, x: im, detect_every=5, use_tracker=False, slow_detector=slow)
    list(va.run(_numbered(16), lookahead=True))
    assert slow.at == [0, 5, 10, 15]
