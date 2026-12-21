"""Plaka tespitçisini data/plates/ üzerindeki elle etiketli plakalarla ve WIDER Face'teki
yanlış alarmlarla değerlendirir.

Kullanım:  python scripts/eval_plates.py [--detector plate|plate-fast|plate-classic] [--wider 200]
Çıktı: results/plate_eval_<tespitçi>.md ve .jpg (kırmızı: tespit, yeşil: etiket),
       results/plate_eval_<tespitçi>_test.jpg (ayrı test seti, etiketsiz: gözle kontrol için)

Not: Klasik yöntemin eşikleri data/plates/ üzerindeki 7 plakaya bakılarak ayarlandı; orada sonucu
iyimserdir. data/plates_test/ ayarlamada hiç kullanılmadı.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection.boxes import iou  # noqa: E402
from detection.paths import read_image  # noqa: E402
from detection import get_detector  # noqa: E402


def covers(det, gt):
    """Tespit, etiketin merkezini içeriyorsa veya örtüşüyorsa plaka bulunmuş sayılır
    (mahremiyet için önemli olan plakanın sansürlenmesidir, kutunun tam oturması değil)."""
    cx, cy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    return iou(det, gt) > 0.1 or (det[0] <= cx <= det[0] + det[2] and det[1] <= cy <= det[1] + det[3])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", default="plate", choices=["plate", "plate-fast", "plate-classic"])
    p.add_argument("--wider", type=int, default=200, help="Yanlış alarm için WIDER resim sayısı (0 = atla)")
    a = p.parse_args()
    labels = json.loads((ROOT / "data" / "plates" / "labels.json").read_text(encoding="utf-8"))
    det = get_detector(a.detector)
    tag = a.detector.replace("-", "_")

    rows, tiles, hit, total, extra = [], [], 0, 0, 0
    for name in sorted(labels):
        img = read_image(str(ROOT / "data" / "plates" / name))
        boxes, gts = det.detect(img), [tuple(b) for b in labels[name]]
        found = [any(covers(b, g) for b in boxes) for g in gts]
        fp = [b for b in boxes if not any(covers(b, g) for g in gts)]
        hit, total, extra = hit + sum(found), total + len(gts), extra + len(fp)
        rows.append(f"| {name} | {sum(found)}/{len(gts)} | {len(fp)} |")
        vis = img.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 4)
        for x, y, w, h in gts:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        t = cv2.resize(vis, (480, int(480 * vis.shape[0] / vis.shape[1])))[:360]
        tiles.append(cv2.copyMakeBorder(t, 0, 360 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(ROOT / "results" / f"plate_eval_{tag}.jpg"),
                np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    # Ayrı test seti (etiketsiz): kutu çıkan resim sayısı + gözle kontrol görseli
    test_files = sorted((ROOT / "data" / "plates_test").glob("*.jpg"))
    tiles, n_any = [], 0
    for f in test_files:
        img = read_image(str(f))
        boxes = det.detect(img)
        n_any += bool(boxes)
        for x, y, w, h in boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), max(3, img.shape[1] // 200))
        t = cv2.resize(img, (400, int(400 * img.shape[0] / img.shape[1])))[:300]
        tiles.append(cv2.copyMakeBorder(t, 0, 300 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(ROOT / "results" / f"plate_eval_{tag}_test.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    wider_line = ""
    if a.wider:
        fs = sorted((ROOT / "data" / "wider" / "WIDER_val" / "images").glob("*/*.jpg"))
        random.Random(1).shuffle(fs)
        t0 = time.perf_counter()
        n_fp = sum(len(det.detect(read_image(str(f)))) > 0 for f in fs[:a.wider])
        ms = 1000 * (time.perf_counter() - t0) / max(1, min(a.wider, len(fs)))
        wider_line = (f"- WIDER Face (plaka etiketi yok, {min(a.wider, len(fs))} rastgele resim): "
                      f"**{n_fp}** resimde en az bir kutu. Ortalama {ms:.0f} ms/resim.")

    md = [f"# Plaka tespiti değerlendirmesi: `{a.detector}`", "",
          f"- Etiketli plakalar (`data/plates/`, Wikimedia Commons): **{hit}/{total}** bulundu, "
          f"etiket dışı fazladan kutu: {extra} (etiketlenmemiş gerçek plakalar da dahil olabilir)",
          f"- Ayrı test seti (`data/plates_test/`, ayarlamada kullanılmadı, etiketsiz): {n_any}/{len(test_files)} "
          f"resimde en az bir kutu. Doğruluğu `plate_eval_{tag}_test.jpg` üzerinde gözle kontrol edin.",
          wider_line, "", "| Görüntü | Bulunan | Fazladan |", "|---|---|---|", *rows, "",
          f"![](plate_eval_{tag}.jpg)", f"![](plate_eval_{tag}_test.jpg)"]
    (ROOT / "results" / f"plate_eval_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:5]))


if __name__ == "__main__":
    main()
