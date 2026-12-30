"""Sonuçlar ekranının verisi: results/ altındaki deney dosyalarından okunur, burada sayı yazılmaz."""
import base64
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import cv2

from anonymize import anonymize
from detection.boxes import expand_box
from detection.identity import DEFAULT_THRESHOLD
from detection.paths import read_image
from detection.yunet import YuNetFaceDetector
from ui.protection import REFERENCE_SIZE, THRESHOLDS
from ui.support import SPECS, call_args

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BLOCK_METHODS = ("mosaic", "shuffle")
PLATES = {"plate": "Dikkatli model (fotoğraf ve video)", "plate_fast": "Hızlı model (canlı kamera)",
          "plate_classic": "Klasik yöntem (modelsiz)"}


def _rows(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _example():
    """Örnek yüz, deneydeki ölçekte: kutunun uzun kenarı REFERENCE_SIZE px olacak şekilde küçültülür."""
    img = read_image(ROOT / "data" / "lena.jpg")
    h, w = img.shape[:2]
    box = expand_box(max(YuNetFaceDetector().detect(img), key=lambda b: b[2] * b[3]), 0.2, w, h)
    k = REFERENCE_SIZE / max(box[2:])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), tuple(round(v * k) for v in box)


def _face(img, box, method=None, strength=0) -> str:
    if method:
        s, kw = call_args(method, strength)
        img = anonymize(img, [box], method, s, **kw)
    x, y, w, h = box
    cx, cy, half = x + w // 2, y + h // 2, REFERENCE_SIZE // 2 + 6
    crop = img[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", crop)[1]).decode()


def _reid() -> dict:
    img, box = _example()
    quality = {(r["method"], r["strength"]): r for r in _rows(RESULTS / "experiments_lfw" / "quality_summary.csv")}
    rows = _rows(RESULTS / "experiments_lfw" / "reid.csv")
    informed = {(r["method"], r["strength"]): float(r["rank1"])
                for r in _rows(RESULTS / "experiments_lfw" / "reid_informed.csv")}
    methods = {}
    for r in rows:
        m, s, q = r["method"], int(r["strength"]), quality[r["method"], r["strength"]]
        entry = methods.setdefault(m, {"label": SPECS[m].label, "unit": "blok" if m in BLOCK_METHODS else "çekirdek",
                                       "safe": THRESHOLDS[m], "points": []})
        entry["points"].append({"strength": s, "rank1": float(r["rank1"]), "informed": informed[m, r["strength"]], "ssim": float(q["ssim_in"]),
                                "ms": float(q["ms"]), "face": _face(img, box, m, s)})
    return {"methods": methods, "original": _face(img, box), "probes": int(rows[0]["n_probes"]),
            "people": round(1 / float(rows[0]["chance"])), "baseline": float(rows[0]["baseline_rank1"]),
            "face_px": REFERENCE_SIZE}


def _faces() -> dict:
    sweep = [json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("detection_eval_yunet_thr*.json")]
    sweep.sort(key=lambda r: r["settings"]["score_threshold"])
    return {"images": sweep[0]["images"], "faces": sweep[0]["faces"], "used": YuNetFaceDetector().net.getScoreThreshold(),
            "sweep": [{"threshold": r["settings"]["score_threshold"], "recall": r["recall"], "precision": r["precision"],
                       "sizes": [v["recall"] for v in r["recall_by_size"].values()]} for r in sweep]}


def _plates() -> list[dict]:
    out = []
    for name, label in PLATES.items():
        text = (RESULTS / f"plate_eval_{name}.md").read_text(encoding="utf-8")
        found, total = re.search(r"\*\*(\d+)/(\d+)\*\* bulundu", text).groups()
        test, test_total = re.search(r"(\d+)/(\d+) resimde", text).groups()
        images, false = re.search(r"(\d+) rastgele resim\): \*\*(\d+)\*\*", text).groups()
        out.append({"label": label, "found": int(found), "total": int(total), "test": int(test), "test_total": int(test_total),
                    "false": int(false), "false_total": int(images), "ms": int(re.search(r"Ortalama (\d+) ms", text)[1])})
    return out


def _people() -> dict:
    rows = _rows(RESULTS / "exempt_lfw.csv")
    return {"used": DEFAULT_THRESHOLD, "people": int(rows[0]["people"]),
            "rows": [{k: float(r[k]) for k in ("threshold", "same", "other")} for r in rows]}


@lru_cache(maxsize=1)
def load() -> dict:
    return {"reid": _reid(), "faces": _faces(), "plates": _plates(), "people": _people()}
