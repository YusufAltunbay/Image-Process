"""Seçilen ayar yüzü yüz tanımaya karşı koruyor mu? LFW deneyinin güvenli eşiklerine dayanan TAHMİN.

Eşikler iki saldırganın kötüsüdür: galerisi sansürsüz olan (safe_threshold.csv) ve yöntemi bilip galerisini de aynı
şekilde sansürleyen (safe_threshold_informed.csv). İkisi de results/experiments_lfw/ altındadır; uzun kenarı medyan 146 px olan yüz kutularında, dikdörtgen
maskeyle ve yumuşatma olmadan ölçüldü. Aynı blok boyutu büyük yüzde daha az gizler; bu yüzden şiddet önce kutu
boyutuna oranlanır. Plaka ve ekran için böyle bir ölçüm yok, burada değerlendirilmez.
"""
import csv
from pathlib import Path

from anonymize.mosaic import adaptive_block_size

EXPERIMENT = Path(__file__).resolve().parent.parent / "results" / "experiments_lfw"
REFERENCE_SIZE = 146  # px; bkz. results/experiments_lfw/BULGULAR.md


def load_thresholds(path) -> dict[str, float | None]:
    """Yöntem -> güvenli şiddet (px, REFERENCE_SIZE kutuda). None: denenen hiçbir şiddet güvenli değil."""
    with open(path, encoding="utf-8", newline="") as f:
        return {r["method"]: float(r["safe_strength"]) if r["safe_strength"] else None for r in csv.DictReader(f)}


def strictest(*tables) -> dict[str, float | None]:
    """Yöntem başına en yüksek eşik; tablolardan birinde güvenli şiddet yoksa None."""
    return {m: None if any(t[m] is None for t in tables) else max(t[m] for t in tables) for m in tables[0]}


THRESHOLDS = strictest(load_thresholds(EXPERIMENT / "safe_threshold.csv"),
                       load_thresholds(EXPERIMENT / "safe_threshold_informed.csv"))


def effective_strength(box, method, strength, base="gaussian", blocks=None) -> tuple[str, int]:
    """Bu kutuya gerçekte uygulanan (yöntem, piksel cinsinden şiddet)."""
    _, _, w, h = box
    if method == "mosaic" and blocks:
        return method, adaptive_block_size(w, h, int(blocks))
    if method == "adaptive":
        return base, max(3, int(round(strength * min(w, h))))
    return method, int(strength)


def assess(face_boxes, method, strength, base="gaussian", blocks=None, shape="rect", feather=0.0, seed=None,
           **_) -> dict:
    """face_boxes: sansürlenen, genişletilmiş yüz kutuları.

    level: 'none' (sansürlenen yüz yok), 'never' (yöntem hiçbir şiddette güvenli çıkmadı),
           'reversible' (sabit tohumlu karıştırma geri alınabilir), 'weak' (en az bir yüzde şiddet yetersiz), 'ok'.
    measured: maske deneydekiyle aynıysa True (elips veya yumuşatma ölçülmedi)."""
    n = len(face_boxes)
    out = {"faces": n, "weak": 0, "measured": shape == "rect" and not feather}
    if not n:
        return {**out, "level": "none"}
    target = base if method == "adaptive" else method
    if target == "shuffle" and seed is not None:
        return {**out, "level": "reversible", "weak": n}
    safe = THRESHOLDS.get(target)
    if safe is None:
        return {**out, "level": "never", "weak": n}
    weak = 0
    for b in face_boxes:
        _, s = effective_strength(b, method, strength, base, blocks)
        weak += s * REFERENCE_SIZE / max(b[2], b[3]) < safe
    return {**out, "level": "weak" if weak else "ok", "weak": weak}
