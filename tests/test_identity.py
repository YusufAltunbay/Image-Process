"""Kişi hariç tutma (detection/identity.py): gerçek YuNet + SFace modelleriyle, data/ içindeki yüzlerle."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from anonymize import anonymize
from detection import get_detector
from detection.identity import (DEFAULT_SFACE, ExemptFaceDetector, FaceMatcher, exempt_detector, find_exempt)
from detection.paths import read_image
from detection.plate import CombinedDetector
from detection.yunet import DEFAULT_MODEL, YuNetFaceDetector

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (DEFAULT_MODEL.exists() and DEFAULT_SFACE.exists()), reason="YuNet/SFace modelleri yok")


@pytest.fixture(scope="module")
def faces():
    return read_image(ROOT / "data" / "lena.jpg"), read_image(ROOT / "data" / "messi5.jpg")


def side_by_side(a, b, h=400):
    ra = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    rb = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    return np.hstack([ra, rb]), ra.shape[1]


def make(img_ref, **kw):
    det = YuNetFaceDetector()
    m = FaceMatcher(det)
    m.add_reference(img_ref)
    return ExemptFaceDetector(det, m, **kw), m


def test_reference_needs_a_face_and_reports_face_count(faces):
    lena, messi = faces
    m = FaceMatcher(YuNetFaceDetector())
    with pytest.raises(ValueError, match="yüz bulunamadı"):
        m.add_reference(np.full((200, 200, 3), 120, np.uint8))
    n, area = m.add_reference(lena)
    assert n == 1 and area > 0 and len(m.refs) == 1
    group, _ = side_by_side(lena, messi)
    n2, _ = FaceMatcher(YuNetFaceDetector()).add_reference(group)   # çok yüzlü referans: en büyüğü alınır
    assert n2 >= 2                                                   # lena + messi5'teki yüzler


def test_same_person_variants_match_and_other_person_does_not(faces):
    lena, messi = faces
    det, m = make(lena)
    for v in (np.clip(lena.astype(int) + 30, 0, 255).astype(np.uint8), cv2.resize(lena, None, fx=.5, fy=.5), lena[:, ::-1].copy()):
        a = det.analyze(v)
        assert len(a["exempt"]) == 1 and a["censor"] == [] and a["exempt"][0][1] >= det.threshold
    b = det.analyze(messi)                              # kalabalık bir fotoğraf: birden çok yabancı yüz
    assert b["exempt"] == [] and len(b["censor"]) >= 1
    assert all(sim < det.threshold - 0.1 for _, sim, _ in b["faces"])   # yabancılar eşikten rahatça uzak


def test_group_photo_exempts_only_the_reference_person(faces):
    lena, messi = faces
    det, _ = make(lena)
    group, split = side_by_side(lena, messi)
    a = det.analyze(group)
    (ebox, _), = a["exempt"]
    assert ebox[0] + ebox[2] / 2 < split                              # açık bırakılan: sol yarı (lena)
    assert len(a["censor"]) >= 1 and all(b[0] + b[2] / 2 > split for b in a["censor"])   # diğer herkes sansürlü, sağda
    out = anonymize(group, det.detect(group), "mosaic", 12, expand=0.0, shape="rect")
    ex, ey, ew, eh = ebox
    assert np.array_equal(out[ey:ey + eh, ex:ex + ew], group[ey:ey + eh, ex:ex + ew])       # referans kişi dokunulmaz
    big = max(a["censor"], key=lambda b: b[2] * b[3])
    cx, cy, cw, ch = big
    assert not np.array_equal(out[cy:cy + ch, cx:cx + cw], group[cy:cy + ch, cx:cx + cw])   # diğerleri sansürlü


def test_no_references_censors_everyone(faces):
    lena, messi = faces
    det = YuNetFaceDetector()
    e = ExemptFaceDetector(det, FaceMatcher(det))
    group, _ = side_by_side(lena, messi)
    assert len(e.detect(group)) == len(YuNetFaceDetector().detect(group)) >= 2 and e.last["exempt"] == []


def test_embedding_failure_is_censored_not_exempted(faces, monkeypatch):
    lena, _ = faces
    det, m = make(lena)
    monkeypatch.setattr(m, "embed", lambda img, row: None)
    assert len(det.detect(lena)) == 1 and det.last["exempt"] == []


def test_only_best_match_is_exempt_by_default(faces):
    lena, _ = faces
    twin = np.hstack([lena, lena])
    det, _ = make(lena)
    assert len(det.analyze(twin)["exempt"]) == 1 and len(det.last["censor"]) == 1
    det2, _ = make(lena, max_exempt=None)
    assert len(det2.analyze(twin)["exempt"]) == 2 and det2.last["censor"] == []


def test_hysteresis_keeps_exempt_between_detections_but_not_for_a_fresh_detector(faces):
    lena, _ = faces
    blurred = cv2.GaussianBlur(lena, (0, 0), 6)
    probe, m = make(lena)
    s = probe.analyze(blurred)["faces"][0][1]
    assert 0.2 < s < 0.99
    thr = s / 0.9                                    # bulanık yüz: eşiğin altında, tutma eşiğinin (0.8×thr) üstünde
    det = ExemptFaceDetector(probe.face_detector, m, threshold=thr)
    assert det.analyze(blurred)["exempt"] == []      # önceki karar yok: sansürlenir
    assert len(det.analyze(lena)["exempt"]) == 1     # net poz: tanındı
    assert len(det.analyze(blurred)["exempt"]) == 1  # histerezis: açık kalır
    det.reset()
    assert det.analyze(blurred)["exempt"] == []      # bellek temizlenince yine sansür


def test_exempt_detector_replaces_yunet_in_combined_tree(faces):
    lena, _ = faces
    det = YuNetFaceDetector()
    m = FaceMatcher(det)
    m.add_reference(lena)
    tree = exempt_detector(get_detector("yunet+plate-classic"), m)
    assert isinstance(tree, CombinedDetector) and find_exempt(tree) is not None
    assert [type(d).__name__ for d in tree.detectors][1] == "PlateDetector"
    assert find_exempt(get_detector("yunet")) is None
    with pytest.raises(ValueError, match="YuNet"):
        exempt_detector(get_detector("haar"), m)
    with pytest.raises(ValueError, match="YuNet"):
        exempt_detector(get_detector("plate-classic"), m)


def test_small_candidate_faces_are_never_exempted(faces):
    lena, _ = faces
    det, _ = make(lena)
    h, w = lena.shape[:2]
    tiny = cv2.resize(lena, (w // 6, h // 6))             # yüz ~25 px: sim yüksek olsa bile açık bırakılmaz
    a = det.analyze(tiny)
    assert a["exempt"] == [] and len(a["censor"]) == 1 and a["faces"][0][1] > 0.4
    assert len(make(lena, min_face=10)[0].analyze(tiny)["exempt"]) == 1   # kapı ayarlanabilir


def test_reference_quality_gates(faces):
    lena, _ = faces
    h, w = lena.shape[:2]
    m = FaceMatcher(YuNetFaceDetector())
    with pytest.raises(ValueError, match="çok küçük"):
        m.add_reference(cv2.resize(lena, (w // 5, h // 5)))
    assert m.refs == []


def test_reset_between_independent_images(faces):
    lena, _ = faces
    blurred = cv2.GaussianBlur(lena, (0, 0), 6)
    probe, m = make(lena)
    thr = probe.analyze(blurred)["faces"][0][1] / 0.9
    det = ExemptFaceDetector(probe.face_detector, m, threshold=thr)
    det.analyze(lena)
    assert det.analyze(blurred, reset=True)["exempt"] == []   # bağımsız görüntü: önceki açık kutu etkisiz


def test_detect_rows_accepts_bgra_and_single_channel(faces):
    lena, _ = faces
    det = YuNetFaceDetector()
    base = det.detect(lena)
    bgra = np.dstack([lena, np.full(lena.shape[:2], 255, np.uint8)])
    assert det.detect(bgra) == base and det.detect(lena[..., :1].copy()) is not None
    assert YuNetFaceDetector.row_box(np.array([np.nan, 0, 10, 10]), 100, 100) is None


# ------------------------------------------------------------------ arayüz yardımcıları ve komut satırı
from ui.support import draw_exempt, make_matcher  # noqa: E402


def _bytes(img, ext=".jpg"):
    return cv2.imencode(ext, img)[1].tobytes()


def test_make_matcher_reports_each_reference(faces):
    lena, messi = faces
    group, _ = side_by_side(lena, messi)
    flat = np.full((200, 200, 3), 120, np.uint8)
    m, notes = make_matcher([("a.jpg", _bytes(lena)), ("bozuk.jpg", b"xx"), ("yuzsuz.jpg", _bytes(flat)), ("grup.jpg", _bytes(group))])
    assert m is not None and len(m.refs) == 2
    levels = dict((n.split(":")[0], l) for l, n in notes)
    assert levels == {"a.jpg": "success", "bozuk.jpg": "error", "yuzsuz.jpg": "error", "grup.jpg": "warning"}
    assert make_matcher([("yuzsuz.jpg", _bytes(flat))])[0] is None


def test_draw_exempt_marks_only_the_requested_face(faces):
    lena, _ = faces
    out = draw_exempt(lena, [((50, 60, 100, 120), 0.62)])
    assert out.shape == lena.shape and not np.array_equal(out, lena) and np.array_equal(lena, faces[0])  # girdi bozulmaz
    assert np.array_equal(out[-20:, -20:], lena[-20:, -20:])                                              # uzak köşe aynı
    assert np.array_equal(draw_exempt(lena, []), lena)


def test_run_video_exempt_cli_end_to_end(faces, tmp_path):
    import subprocess, sys, os
    lena, messi = faces
    group, split = side_by_side(lena, messi)
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (group.shape[1], group.shape[0]))
    for _ in range(12):
        vw.write(group)
    vw.release()
    ref = tmp_path / "ref.jpg"
    ref.write_bytes(_bytes(lena))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "run_video.py", "--source", str(src), "--output", str(dst), "--exempt", str(ref),
                        "--no-tracker", "--detect-every", "1"], cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8")
    assert r.returncode == 0 and "Referans" in r.stdout, r.stderr
    cap = cv2.VideoCapture(str(dst))
    ok, frame = cap.read()
    cap.release()
    assert ok
    ex_box = YuNetFaceDetector().detect(lena)[0]                 # lena sol yarıda, kutu aynı konumda
    x, y, w, h = ex_box
    diff_ex = np.abs(frame[y:y + h, x:x + w].astype(int) - group[y:y + h, x:x + w].astype(int)).mean()
    others = [b for b in YuNetFaceDetector().detect(group) if b[0] > split]
    bx, by, bw, bh = max(others, key=lambda b: b[2] * b[3])
    diff_ot = np.abs(frame[by:by + bh, bx:bx + bw].astype(int) - group[by:by + bh, bx:bx + bw].astype(int)).mean()
    assert diff_ex < 8 < diff_ot                                  # referans kişi açık (yalnızca codec gürültüsü), diğeri sansürlü
    bad = subprocess.run([sys.executable, "run_video.py", "--source", str(src), "--exempt", str(tmp_path / "yok.jpg")],
                         cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8")
    assert bad.returncode == 2 and "okunamadı" in bad.stderr and "Traceback" not in bad.stderr


def test_draw_exempt_label_is_ascii_and_orange(faces):
    lena, _ = faces
    out = draw_exempt(lena, [((50, 60, 100, 120), 0.62)])
    ring = out[60, 50:150].reshape(-1, 3)                      # çerçevenin üst kenarı
    assert (ring == np.array([0, 140, 255])).all(axis=1).any()  # BGR turuncu (mavi değil)
    import inspect
    assert inspect.signature(draw_exempt).parameters["label"].default.isascii()
