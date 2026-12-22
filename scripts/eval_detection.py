"""Tespitçiyi WIDER Face doğrulama setinde değerlendirir.

Kullanım:
  python scripts/eval_detection.py --wider-root data/wider --limit 500 --detector yunet

Beklenen klasör yapısı:
  data/wider/WIDER_val/images/<olay>/<resim>.jpg
  data/wider/wider_face_split/wider_face_val_bbx_gt.txt

Çıktı: results/detection_eval_<tespitçi>.json ve .md
Yüz boyutuna göre recall ayrıca raporlanır (küçük <32 px, orta 32-96, büyük >96),
çünkü mahremiyet açısından en riskli durum kaçırılan küçük yüzlerdir.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import get_detector  # noqa: E402
from detection.paths import read_image  # noqa: E402
from evaluation.detection_metrics import match_with_ignore  # noqa: E402
from evaluation.wider import parse_wider_annotations, split_gt  # noqa: E402

BUCKETS = [("kucuk (<32px)", 0, 32), ("orta (32-96px)", 32, 96), ("buyuk (>96px)", 96, 10 ** 9)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wider-root", default=str(ROOT / "data" / "wider"))
    p.add_argument("--detector", default="yunet", choices=["yunet", "yunet-fine", "haar"])
    p.add_argument("--limit", type=int, default=500, help="Rastgele seçilecek resim sayısı (0 = hepsi)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--min-size", type=int, default=10, help="Bundan küçük yüzler yok sayılır")
    p.add_argument("--score-threshold", type=float, default=None,
                   help="YuNet güven eşiği (varsayılan 0.45). Düşük eşik = daha yüksek recall")
    p.add_argument("--tag", default="", help="Çıktı dosya adına eklenecek etiket")
    a = p.parse_args()

    root = Path(a.wider_root)
    ann = root / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    if not ann.exists():
        p.error(f"WIDER FACE doğrulama kümesi bulunamadı: {ann}. --wider-root ile veri klasörünü verin "
                "(beklenen: <kök>/wider_face_split/wider_face_val_bbx_gt.txt ve <kök>/WIDER_val/images/).")
    images = parse_wider_annotations(root / "wider_face_split" / "wider_face_val_bbx_gt.txt")
    if a.limit:
        random.Random(a.seed).shuffle(images)
        images = images[:a.limit]

    kw = {"score_threshold": a.score_threshold} if a.score_threshold is not None else {}
    det = get_detector(a.detector, **kw)
    tp = fp = n_gt = 0
    bucket_hit = {b[0]: [0, 0] for b in BUCKETS}
    elapsed = 0.0
    for k, item in enumerate(images, 1):
        img = read_image(root / "WIDER_val" / "images" / item.path)  # imdecode: Unicode yol güvenli
        if img is None:
            print(f"okunamadı: {item.path}")
            continue
        gt, ignore = split_gt(item.faces, a.min_size)
        t0 = time.perf_counter()
        pred = det.detect(img)
        elapsed += time.perf_counter() - t0
        found, f = match_with_ignore(pred, gt, ignore, a.iou)
        tp, fp, n_gt = tp + sum(found), fp + f, n_gt + len(gt)
        for box, ok in zip(gt, found):
            size = max(box[2], box[3])
            for name, lo, hi in BUCKETS:
                if lo <= size < hi:
                    bucket_hit[name][0] += ok
                    bucket_hit[name][1] += 1
        if k % 50 == 0:
            print(f"{k}/{len(images)}")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    res = {
        "detector": a.detector, "images": len(images), "faces": n_gt, "tp": tp, "fp": fp, "fn": n_gt - tp,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fps": len(images) / elapsed if elapsed else 0.0,
        "recall_by_size": {k: {"found": v[0], "total": v[1], "recall": v[0] / v[1] if v[1] else None}
                           for k, v in bucket_hit.items()},
        "settings": {"score_threshold": a.score_threshold, "iou": a.iou, "min_size": a.min_size, "limit": a.limit, "seed": a.seed},
    }
    stem = f"detection_eval_{a.detector}{('_' + a.tag) if a.tag else ''}"
    out_json, out_md = ROOT / "results" / f"{stem}.json", ROOT / "results" / f"{stem}.md"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# Tespit değerlendirmesi: {a.detector}", "",
          f"WIDER Face val, {len(images)} resim, {n_gt} yüz (IoU >= {a.iou}, <{a.min_size}px yüzler yok sayıldı)", "",
          "| Metrik | Değer |", "|---|---|",
          f"| Precision | {precision:.3f} |", f"| Recall | {recall:.3f} |", f"| F1 | {res['f1']:.3f} |",
          f"| FPS | {res['fps']:.1f} |", "", "| Yüz boyutu | Bulunan / Toplam | Recall |", "|---|---|---|"]
    for k, v in res["recall_by_size"].items():
        md.append(f"| {k} | {v['found']} / {v['total']} | {v['recall']:.3f} |" if v["total"] else f"| {k} | 0 / 0 | - |")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
