"""Kod incelemesinde bulunan hataların regresyon testleri."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from anonymize import anonymize
from anonymize.core import clip_box, shape_mask
from anonymize.filters import median_cv, median_manual
from anonymize.shuffle import shuffle_region
from detection.boxes import expand_box
from detection.paths import read_image
from evaluation.metrics import box_metrics
from ui.compare import compare_html

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(11)
IMG = RNG.integers(0, 256, (200, 300, 3), dtype=np.uint8)
UTF8 = {**os.environ, "PYTHONIOENCODING": "utf-8"}


# ---- 1) çakışan kutularda ellipse/feather sansürü geri açmamalı (mahremiyet sızıntısı)
def _coverage(box, kw):
    """Kutunun etkilediği pikseller (yöntemden bağımsız): bölgeyi önce hep 0 sonra hep 255 ile doldurup
    herhangi birinde değişen pikseller (tek bir sabit değer bazı piksellerde körleşebilir)."""
    from anonymize.core import apply_to_boxes
    cov = np.zeros(IMG.shape[:2], bool)
    for v in (0, 255):
        res = apply_to_boxes(IMG, [box], lambda r, v=v: np.full_like(r, v), 0.0, kw.get("shape", "rect"),
                             kw.get("feather", 0.0))
        cov |= np.any(res != IMG, axis=2)
    return cov


def _revert_count(method, kw, boxes, strength=12):
    """Yalnızca bir kutunun etkilediği piksellerde birleşik sonuç, o kutunun tek başına sonucuyla aynı olmalı
    (diğer kutu orada orijinali geri yazmamalı). Dönen: tutarsız piksel sayısı (0 beklenir)."""
    both = anonymize(IMG, boxes, method, strength, **kw)
    cover = [_coverage(b, kw) for b in boxes]
    bad = 0
    for i, box in enumerate(boxes):
        single = anonymize(IMG, [box], method, strength, **kw)
        others = np.zeros_like(cover[0])
        for j, c in enumerate(cover):
            if j != i:
                others |= c
        sel = cover[i] & ~others
        diff = np.abs(both.astype(int) - single.astype(int)).max(axis=2)
        reverted = np.all(both == IMG, axis=2) & np.any(single != IMG, axis=2)
        # >2 seviye fark veya orijinale dönüş hatadır; ≤1-2 seviye, diğer kutunun ~sıfır opaklıktaki
        # yumuşatma bandından gelen yuvarlama farkıdır.
        bad += int(((diff > 2) & sel).sum() + (reverted & sel).sum())
    return bad


@pytest.mark.parametrize("method", ["mosaic", "gaussian", "mean", "median", "motion", "shuffle"])
@pytest.mark.parametrize("kw", [{"shape": "ellipse"}, {"shape": "ellipse", "feather": 0.15},
                                {"shape": "rect", "feather": 0.2}])
def test_overlapping_boxes_do_not_reveal_each_other(method, kw):
    boxes = [(40, 40, 100, 100), (110, 60, 100, 100)]
    assert _revert_count(method, kw, boxes) == 0
    assert _revert_count(method, kw, boxes[::-1]) == 0


def test_overlap_ellipse_corner_of_second_box_keeps_first_anonymized():
    b1, b2 = (40, 40, 100, 100), (110, 60, 100, 100)
    both = anonymize(IMG, [b1, b2], "mosaic", 12, shape="ellipse", feather=0.15)
    x, y, w, h = b1
    m1 = np.zeros(IMG.shape[:2], bool)
    m1[y:y + h, x:x + w] = shape_mask(h, w, "ellipse") > 0
    x, y, w, h = b2
    m2 = np.zeros_like(m1)
    m2[y:y + h, x:x + w] = True
    assert not (m1 & m2 & np.all(both == IMG, axis=2)).any()       # önceden 57 piksel orijinale dönüyordu


def test_three_overlapping_faces_and_adaptive():
    boxes = [(30, 40, 90, 90), (90, 50, 90, 90), (150, 45, 90, 90)]
    for kw in ({"shape": "ellipse", "feather": 0.1}, {"shape": "ellipse"}):
        assert _revert_count("mosaic", kw, boxes) == 0
    out = anonymize(IMG, boxes, "adaptive", 0.2, base="mosaic", shape="ellipse", feather=0.15)
    # her kutunun elips içi (merkez bölgesi) orijinalden farklı olmalı
    for x, y, w, h in boxes:
        c = out[y + h // 2 - 15:y + h // 2 + 15, x + w // 2 - 15:x + w // 2 + 15]
        assert not (c == IMG[y + h // 2 - 15:y + h // 2 + 15, x + w // 2 - 15:x + w // 2 + 15]).all()


def test_input_not_modified_by_adaptive():
    before = IMG.copy()
    anonymize(IMG, [(10, 10, 60, 60), (40, 40, 60, 60)], "adaptive", 0.2, base="gaussian", feather=0.1)
    assert (IMG == before).all()
    assert (anonymize(IMG, [], "adaptive", 0.2) == IMG).all()


# ---- 2) YuNet negatif koordinat
def _yunet_with(rows, w=200, h=200):
    from detection.yunet import YuNetFaceDetector
    det = object.__new__(YuNetFaceDetector)

    class Net:
        def setInputSize(self, s): pass
        def detect(self, img): return None, np.array(rows, dtype=np.float32)
    det.net, det._size = Net(), None
    return det.detect(np.zeros((h, w, 3), np.uint8))


def test_yunet_negative_origin_keeps_real_edges():
    (x, y, bw, bh), = _yunet_with([[-10, 5, 50, 50] + [0] * 11])
    assert (x, bw) == (0, 40)                        # sağ kenar 40 (eskiden 50'ye kayıyordu)
    (x, y, bw, bh), = _yunet_with([[5, -20, 50, 60] + [0] * 11])
    assert (y, bh) == (0, 40)
    (x, y, bw, bh), = _yunet_with([[170, 180, 50, 50] + [0] * 11])
    assert (x + bw, y + bh) == (200, 200)            # sağ/alt taşma kırpılır
    assert _yunet_with([[-60, 5, 50, 50] + [0] * 11]) == []     # tamamen dışarıda
    assert _yunet_with([[10, 10, 40, 40] + [0] * 11]) == [(10, 10, 40, 40)]


# ---- 3) Unicode yolda görüntü okuma
def test_read_image_unicode_path(tmp_path):
    d = tmp_path / "Masaüstü_ğış"
    d.mkdir()
    ok, buf = cv2.imencode(".png", IMG)
    buf.tofile(str(d / "yüz.png"))
    assert (read_image(d / "yüz.png") == IMG).all()
    assert read_image(d / "yok.png") is None
    (d / "bos.png").write_bytes(b"")
    assert read_image(d / "bos.png") is None
    (d / "bozuk.png").write_bytes(b"xxxx")
    assert read_image(d / "bozuk.png") is None


# ---- 4) process_video kaynağı yalnızca bir kez açar
def test_process_video_opens_source_once(monkeypatch):
    from detection import get_detector
    from detection.video import VideoAnonymizer, process_video
    opened, real = [], cv2.VideoCapture

    def counting(*a, **k):
        opened.append(a)
        return real(*a, **k)
    monkeypatch.setattr(cv2, "VideoCapture", counting)
    va = VideoAnonymizer(get_detector("yunet"), lambda f, b: anonymize(f, b, "mosaic", 16), detect_every=5)
    st = process_video(str(ROOT / "data" / "test_pan.mp4"), None, va)
    assert st["frames"] == 60 and len(opened) == 1


def test_process_video_missing_source_raises_and_releases(monkeypatch):
    from detection import get_detector
    from detection.video import VideoAnonymizer, process_video
    va = VideoAnonymizer(get_detector("yunet"), lambda f, b: f)
    with pytest.raises(IOError):
        process_video("yok_dosya.mp4", None, va)


def test_process_video_releases_on_error(monkeypatch):
    from detection.video import VideoAnonymizer, process_video
    released = []
    real = cv2.VideoCapture

    class Spy:
        def __init__(self, *a):
            self.c = real(*a)
        def __getattr__(self, n):
            return getattr(self.c, n)
        def release(self):
            released.append(1)
            self.c.release()
    monkeypatch.setattr(cv2, "VideoCapture", Spy)

    def boom(f, b):
        raise RuntimeError("x")
    va = VideoAnonymizer(type("D", (), {"detect": lambda self, f: []})(), boom)
    with pytest.raises(RuntimeError):
        process_video(str(ROOT / "data" / "test_pan.mp4"), None, va)
    assert released


# ---- 5) run_video CLI seçenekleri
def _run_video(tmp_path, *args):
    out = tmp_path / "o.mp4"
    r = subprocess.run([sys.executable, str(ROOT / "run_video.py"), "--source", str(ROOT / "data" / "test_pan.mp4"),
                        "--output", str(out), "--no-tracker", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(ROOT))
    return r, out


@pytest.mark.parametrize("args", [
    ["--method", "adaptive", "--strength", "0.2", "--base", "mosaic"],
    ["--method", "adaptive", "--base", "gaussian"],
    ["--method", "gaussian", "--strength", "15", "--impl", "manual"],
    ["--method", "motion", "--strength", "21", "--angle", "45"],
    ["--method", "shuffle", "--strength", "8", "--seed", "3"],
    ["--method", "median", "--strength", "9", "--expand", "0.3"],
    ["--blocks", "0", "--strength", "16", "--shape", "rect", "--feather", "0"],
])
def test_run_video_cli_options(tmp_path, args):
    r, out = _run_video(tmp_path, *args)
    assert r.returncode == 0, r.stderr
    assert "60 kare" in r.stdout and out.stat().st_size > 1000


def test_run_video_adaptive_rejects_pixel_strength(tmp_path):
    r, _ = _run_video(tmp_path, "--method", "adaptive", "--strength", "16")
    assert r.returncode == 2 and "orand" in r.stderr


# ---- 6) elips maskesinde kalite metrikleri yalnızca elips içinde
def test_ellipse_metrics_not_inflated_by_untouched_corners():
    box = [(40, 40, 100, 100)]
    out = anonymize(IMG, box, "mosaic", 16, shape="ellipse")
    rect_m = box_metrics(IMG, out, box)
    ell_m = box_metrics(IMG, out, box, shape="ellipse")
    assert ell_m["psnr_in"] < rect_m["psnr_in"] and ell_m["ssim_in"] < rect_m["ssim_in"]
    assert ell_m["leak_px"] == 0
    # elips içi PSNR'ı elle hesapla
    m = shape_mask(100, 100, "ellipse") > 0
    a, b = IMG[40:140, 40:140].astype(float)[m], out[40:140, 40:140].astype(float)[m]
    assert ell_m["psnr_in"] == pytest.approx(10 * np.log10(255 ** 2 / np.mean((a - b) ** 2)), rel=1e-6)


def test_ellipse_metrics_edge_cases():
    out = anonymize(IMG, [(5, 5, 2, 2), (0, 0, 1, 1), (100, 100, 30, 3)], "mean", 3, shape="ellipse")
    m = box_metrics(IMG, out, [(5, 5, 2, 2), (0, 0, 1, 1), (100, 100, 30, 3)], shape="ellipse")
    assert np.isfinite(m["psnr_in"]) or m["psnr_in"] == float("inf")
    g = IMG[..., 0]
    assert np.isfinite(box_metrics(g, anonymize(g, [(40, 40, 60, 60)], "mean", 9), [(40, 40, 60, 60)],
                                   shape="ellipse")["ssim_in"])
    assert np.isnan(box_metrics(IMG, IMG, [], shape="ellipse")["psnr_in"])


# ---- 7) median_cv her dtype'ta
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64])
@pytest.mark.parametrize("k", [3, 5, 9])
def test_median_cv_all_dtypes(dtype, k):
    r = (RNG.random((30, 30, 3)) * 200).astype(dtype)
    a, b = median_cv(r, k), median_manual(r, k)
    assert a.dtype == r.dtype and np.abs(a.astype(float) - b.astype(float)).max() == 0


# ---- 8) clip_box ve detection.expand_box aynı yuvarlama
@pytest.mark.parametrize("seed", range(5))
def test_clip_box_matches_detection_expand_box(seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        W, H = int(rng.integers(50, 400)), int(rng.integers(50, 400))
        box = (int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(1, 120)), int(rng.integers(1, 120)))
        e = float(rng.choice([0.0, 0.1, 0.2, 0.25, 0.33, 0.5]))
        eb = expand_box(box, e, W, H)
        x1, y1, x2, y2 = clip_box(box, (H, W), e)
        if eb is None:
            assert x2 <= x1 or y2 <= y1
        else:
            assert (x1, y1, x2 - x1, y2 - y1) == tuple(eb)


# ---- 9) vektörel shuffle
@pytest.mark.parametrize("shape", [(16, 16, 3), (13, 10), (37, 48, 3), (5, 5, 4), (1, 9), (9, 1, 3)])
@pytest.mark.parametrize("b", [1, 2, 4, 8, 100])
def test_shuffle_vectorized_preserves_block_multisets(shape, b):
    r = RNG.integers(0, 256, shape, dtype=np.uint8)
    out = shuffle_region(r, b, seed=5)
    assert out.shape == r.shape and out.dtype == r.dtype
    h, w = shape[:2]
    for y in range(0, h, b):
        for x in range(0, w, b):
            a = np.sort(r[y:y + b, x:x + b].reshape(-1, *r.shape[2:]), axis=0)
            c = np.sort(out[y:y + b, x:x + b].reshape(-1, *r.shape[2:]), axis=0)
            assert (a == c).all()
    assert (shuffle_region(r, b, 5) == out).all()                     # deterministik
    if b > 1 and r.shape[0] * r.shape[1] > 12:
        assert not (shuffle_region(r, b, 6) == out).all()             # farklı seed -> farklı


def test_shuffle_actually_permutes_each_block_independently():
    r = np.arange(64 * 64, dtype=np.int32).reshape(64, 64)
    out = shuffle_region(r, 8, 0)
    p0 = out[:8, :8].ravel() - r[:8, :8].ravel()
    p1 = out[:8, 8:16].ravel() - r[:8, 8:16].ravel()
    assert not (p0 == 0).all() and not np.array_equal(np.argsort(out[:8, :8].ravel()), np.argsort(out[:8, 8:16].ravel()))
    assert p1.shape == p0.shape


# ---- 10) reid kimlik sözlüğü, 11) html.escape
def test_reid_attack_index_matches_ids():
    from evaluation import ReidAttack, pixel_embedder
    samples = [(IMG[:100, :100].copy(), (10, 10, 60, 60), f"id{i % 3}") for i in range(9)]
    a = ReidAttack(samples, pixel_embedder())
    assert a._index == {ident: i for i, ident in enumerate(a.ids)}


def test_compare_html_escapes_labels():
    h = compare_html(IMG, IMG, left_label="<script>alert(1)</script>", right_label='"x"&')
    assert "<script>alert(1)</script>" not in h and "&lt;script&gt;" in h and "&quot;x&quot;&amp;" in h


def test_call_args_shared_between_cli_and_ui():
    from anonymize.params import call_args
    from ui.support import call_args as ui_call_args
    assert call_args is ui_call_args


# ---- ajan incelemesinden: tutarlılık ve anlaşılır hatalar
def test_masked_ssim_with_full_mask_equals_plain_ssim():
    from evaluation.metrics import _masked_metrics, ssim
    a = IMG[:80, :90]
    b = anonymize(IMG, [(0, 0, 90, 80)], "gaussian", 9)[:80, :90]
    _, s_masked = _masked_metrics(a, b, np.ones(a.shape[:2], bool))
    assert s_masked == pytest.approx(ssim(a, b), abs=1e-9)


def test_run_video_missing_source_gives_clean_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run_video.py"), "--source", "yok_dosya.mp4",
                        "--output", str(tmp_path / "o.mp4")], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(ROOT), env=UTF8)
    assert r.returncode == 2 and "açılamadı" in r.stderr and "Traceback" not in r.stderr


def test_eval_detection_missing_wider_gives_clean_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_detection.py"), "--wider-root",
                        str(tmp_path / "yok")], capture_output=True, text=True, encoding="utf-8", errors="replace", env=UTF8)
    assert r.returncode == 2 and "bulunamadı" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("base", ["shuffle", "motion", "median"])
def test_adaptive_overlap_with_ellipse_feather_per_base(base):
    boxes = [(40, 40, 100, 100), (110, 60, 100, 100)]
    kw = {"shape": "ellipse", "feather": 0.15, "base": base}
    both = anonymize(IMG, boxes, "adaptive", 0.2, **kw)
    single = anonymize(IMG, [boxes[0]], "adaptive", 0.2, **kw)
    cover = [_coverage(b, kw) for b in boxes]
    sel = cover[0] & ~cover[1]
    diff = np.abs(both.astype(int) - single.astype(int)).max(axis=2)
    assert int(((diff > 2) & sel).sum()) == 0


def test_sface_embedder_cache_keeps_reference_alive():
    """id() yeniden kullanılsa bile önbellek yanlış görüntünün noktalarını döndürmemeli."""
    sf, yn = ROOT / "models" / "face_recognition_sface_2021dec.onnx", ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    if not (sf.exists() and yn.exists()):
        pytest.skip("SFace/YuNet modeli yok")
    from detection.paths import cv_safe_path
    from evaluation.reid import sface_aligned_embedder
    emb = sface_aligned_embedder(cv_safe_path(sf), cv_safe_path(yn))
    face = read_image(ROOT / "data" / "lena.jpg")
    box = (208, 183, 146, 207)
    e1 = emb(face, box, face)
    ref = face.copy()
    e2 = emb(face, box, ref)           # farklı nesne, aynı içerik -> yeniden hesaplanır, aynı sonuç
    assert np.allclose(e1, e2, atol=1e-6)
    blank = np.zeros_like(face)
    with pytest.raises(ValueError):    # yüzsüz referans: önceki görüntünün noktaları kullanılmamalı
        emb(face, box, blank)
