"""Plaka tespitçisini data/plates/ üzerindeki elle etiketli plakalarla ve WIDER Face'teki
yanlış alarmlarla değerlendirir.

Kullanım:  python scripts/eval_plates.py [--wider 200]
Çıktı: results/plate_eval.md ve results/plate_eval.jpg (kırmızı: tespit, yeşil: etiket)

Not: Eşikler aynı 7 plakaya bakılarak ayarlandı; bu bir eğitim/test ayrımı değildir.
Gerçek başarı için ayarlamada kullanılmamış yeni plaka fotoğraflarıyla ölçülmelidir.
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
from detection.plate import PlateDetector  # noqa: E402


def covers(det, gt):
    """Tespit, etiketin merkezini içeriyorsa veya örtüşüyorsa plaka bulunmuş sayılır
    (mahremiyet için önemli olan plakanın sansürlenmesidir, kutunun tam oturması değil)."""
    cx, cy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    return iou(det, gt) > 0.1 or (det[0] <= cx <= det[0] + det[2] and det[1] <= cy <= det[1] + det[3])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wider", type=int, default=200, help="Yanlış alarm için WIDER resim sayısı (0 = atla)")
    a = p.parse_args()
    labels = json.loads((ROOT / "data" / "plates" / "labels.json").read_text(encoding="utf-8"))
    det = PlateDetector()

    rows, tiles, hit, total, extra = [], [], 0, 0, 0
    for name in sorted(labels):
        img = cv2.imread(str(ROOT / "data" / "plates" / name))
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
    cv2.imwrite(str(ROOT / "results" / "plate_eval.jpg"),
                np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    wider_line = ""
    if a.wider:
        fs = sorted((ROOT / "data" / "wider" / "WIDER_val" / "images").glob("*/*.jpg"))
        random.Random(1).shuffle(fs)
        t0 = time.perf_counter()
        n_fp = sum(len(det.detect(cv2.imread(str(f)))) > 0 for f in fs[:a.wider])
        ms = 1000 * (time.perf_counter() - t0) / max(1, min(a.wider, len(fs)))
        wider_line = (f"- WIDER Face (plaka etiketi yok, {min(a.wider, len(fs))} rastgele resim): "
                      f"**{n_fp}** resimde en az bir kutu. Çoğu tabela/yazıdır. Ortalama {ms:.0f} ms/resim.")

    md = ["# Plaka tespiti değerlendirmesi", "",
          f"- Etiketli plakalar (`data/plates/`, Wikimedia Commons): **{hit}/{total}** bulundu, "
          f"etiket dışı fazladan kutu: {extra} (etiketlenmemiş gerçek plakalar da dahil olabilir)",
          wider_line, "- Eşikler aynı fotoğraflara bakılarak ayarlandı: sonuç iyimserdir.", "",
          "| Görüntü | Bulunan | Fazladan |", "|---|---|---|", *rows, "", "![](plate_eval.jpg)"]
    (ROOT / "results" / "plate_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:5]))


if __name__ == "__main__":
    main()
