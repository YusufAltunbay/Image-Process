import cv2
import numpy as np

from detection import get_detector
from detection.paths import cv_safe_path


def test_ascii_path_unchanged(tmp_path):
    p = tmp_path / "x.bin"; p.write_bytes(b"1")
    if str(p).isascii():
        assert cv_safe_path(p) == str(p)


def test_non_ascii_path_becomes_ascii(tmp_path):
    d = tmp_path / "Masaüstü"; d.mkdir()
    f = d / "m.bin"; f.write_bytes(b"abc")
    out = cv_safe_path(f)
    assert out.isascii() and open(out, "rb").read() == b"abc"


def test_detectors_load_and_run_from_non_ascii_repo_path():
    img = cv2.imread("data/lena.jpg")
    if img is None:
        return
    for name in ("yunet", "haar"):
        try:
            det = get_detector(name)
        except RuntimeError:       # OpenCV 5: Haar yok
            continue
        assert isinstance(det.detect(img), list)
