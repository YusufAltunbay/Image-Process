"""Açık ekran / kapalı ya da arkası dönük cihaz sınıflandırıcısını eğitir ve ölçer (detection/screen_state.py).

Kullanım: python scripts/download_coco_screens.py; pip install scikit-learn; python scripts/train_screen_state.py
Etiketler: data/coco_screen_state.json (COCO 2017 doğrulama setindeki tespitler, elle etiketlendi).
Çıktı: models/screen_on.npz ve results/screen_state_eval.json, .md
Ölçüm 8 parçalı çapraz doğrulamadır: bir fotoğrafın cihazları, o fotoğrafı hiç görmemiş modelle sınanır.
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection.paths import read_image  # noqa: E402
from detection.screen_state import THRESHOLD, WEIGHTS, describe  # noqa: E402
from detection.yolo import FEATURES, YoloDetector  # noqa: E402

LABELS = {"laptop": "dizüstü", "tv": "televizyon / monitör", "cell phone": "telefon"}
# (giriş boyutu, ayna, gama): fotoğraf ve canlı kamera ayarı + eğitim için çeşitlendirme
VARIANTS = ((960, False, 1.0), (640, False, 1.0), (960, True, 1.0), (960, False, 1.6), (640, True, 0.6))


def features(rows, images: Path):
    """(X, y, fotoğraf, sınıf, çeşit) — her cihaz için VARIANTS kadar satır."""
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    base = YoloDetector()
    dets = {size: YoloDetector(session=base.session, imgsz=size) for size in (640, 960)}
    for d in dets.values():
        d._outputs = [d._outputs[0], *(n for n, _ in FEATURES)]    # ağırlık dosyası henüz yokken de

    def one(name):
        original, out = read_image(images / name), []
        for v, (size, flip, gamma) in enumerate(VARIANTS):
            img = original[:, ::-1].copy() if flip else original
            if gamma != 1:
                img = cv2.LUT(img, (255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))
            _, maps, k, pad = dets[size].forward(img)
            for r in by_image[name]:
                x, y, w, h = r["box"]
                x = img.shape[1] - x - w if flip else x
                out.append((describe(maps, (x * k + pad[0], y * k + pad[1], w * k, h * k)), r["state"] == "on", name, r["class"], v))
        return out
    with ThreadPoolExecutor(4) as ex:
        flat = [r for part in ex.map(one, sorted(by_image)) for r in part]
    return [np.array(c) for c in zip(*flat)]


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    all_rows = json.loads((ROOT / "data" / "coco_screen_state.json").read_text(encoding="utf-8"))
    rows = [r for r in all_rows if r["state"] != "unsure"]
    X, y, image, cls, variant = features(rows, ROOT / "data" / "coco" / "val2017")

    def fit(X, y):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=500, class_weight="balanced")).fit(X, y)
    p = np.zeros(len(y))
    for train, test in GroupKFold(8).split(X, y, image):
        p[test] = fit(X[train], y[train]).predict_proba(X[test])[:, 1]

    def rates(mask, t=THRESHOLD):
        on, off = mask & y, mask & ~y
        return {"on": int(on.sum()), "on_kept": int((p[on] >= t).sum()), "off": int(off.sum()), "off_skipped": int((p[off] < t).sum())}
    photo, live = variant == 0, variant == 1
    res = {"threshold": THRESHOLD, "unsure": len(all_rows) - len(rows), "photo": rates(photo), "live": rates(live),
           "classes": {c: rates(photo & (cls == c)) for c in LABELS},
           "sweep": [{"threshold": t, **rates(photo, t)} for t in (0.1, 0.2, 0.33, 0.5, 0.65)]}
    final = fit(X, y)
    scaler, lr = final[0], final[1]
    np.savez_compressed(WEIGHTS, mean=scaler.mean_.astype(np.float32), scale=scaler.scale_.astype(np.float32),
                        coef=lr.coef_[0].astype(np.float32), intercept=np.float32(lr.intercept_[0]))
    out = ROOT / "results" / "screen_state_eval.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def line(name, r):
        return (f"| {name} | {r['on_kept']}/{r['on']} (%{100 * r['on_kept'] / r['on']:.1f}) | "
                f"{r['off_skipped']}/{r['off']} (%{100 * r['off_skipped'] / r['off']:.1f}) |")
    head = ["| {} | Açık ekran sansürlendi | Kapalı/arkası dönük ayıklandı |", "|---|---|---|"]
    md = ["# Açık ekran ayrımı", "",
          "Ekran modelinin COCO 2017 doğrulama setinde bulduğu cihazlar (yanlış kutular dahil) elle etiketlendi. "
          f"{res['photo']['on']} açık, {res['photo']['off']} kapalı / arkası dönük / ekran olmayan; kararsız kalınan "
          f"{res['unsure']} cihaz ölçüme alınmadı. 8 parçalı çapraz doğrulama, eşik {THRESHOLD}.", "",
          head[0].format("Ayar"), head[1], line("fotoğraf ve video (960 px)", res["photo"]), line("canlı kamera (640 px)", res["live"]), "",
          head[0].format("Tür (960 px)"), head[1], *(line(LABELS[c], r) for c, r in res["classes"].items()), "",
          head[0].format("Eşik (960 px)"), head[1], *(line(str(r["threshold"]), r) for r in res["sweep"]), "",
          "## Sınırlar", "",
          "- Oranlar yalnızca bulunan cihazlar içindir; hiç bulunmayan ekranlar için results/screen_eval.md'ye bakın.",
          "- Etiketleri tek kişi, küçük kesitlere bakarak verdi. Eşik de bu veride seçildi; başka fotoğraflarda sonuç biraz farklı olabilir.",
          "- Model girişinde 40 px'ten küçük cihazlarda karar verilmez, hepsi sansürlenir."]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
