"""Kişi hariç tutma eşiği: LFW'de aynı kişinin farklı fotoğrafı ve yabancılar için tanıma oranı (kişi başına 2 fotoğraf).

Çalıştır:  python scripts/eval_exempt_lfw.py   (data/lfw gerekir)
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detection.identity import FaceMatcher  # noqa: E402
from detection.paths import read_image  # noqa: E402
from detection.yunet import YuNetFaceDetector  # noqa: E402

THRESHOLDS = (0.32, 0.363, 0.40, 0.45, 0.50)
matcher = FaceMatcher(YuNetFaceDetector())


def embed(path):
    img = read_image(path)
    rows = matcher.detector.detect_rows(img)
    return matcher.embed(img, max(rows, key=lambda r: r[2] * r[3])) if rows else None


people = [p for p in sorted((ROOT / "data" / "lfw" / "lfw").iterdir()) if len(list(p.glob("*.jpg"))) > 1]
random.Random(0).shuffle(people)
pairs = [[embed(f) for f in sorted(p.glob("*.jpg"))[:2]] for p in people[:500]]
pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
sims = np.array([a for a, _ in pairs]) @ np.array([b for _, b in pairs]).T
same, other = np.diag(sims), sims[~np.eye(len(sims), dtype=bool)]
print(f"{len(same)} kişi, {len(other)} yabancı çift")
out = ROOT / "results" / "exempt_lfw.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows([["threshold", "people", "same", "other"],
                             *([t, len(same), (same >= t).mean(), (other >= t).mean()] for t in THRESHOLDS)])
for t in THRESHOLDS:
    print(f"eşik {t:.3f}: tanınan %{100 * (same >= t).mean():.1f}, karışan yabancı %{100 * (other >= t).mean():.3f}")
