"""Ekran tespitçisini COCO 2017 doğrulama setinde ölçer (önce scripts/download_coco_screens.py).

Kullanım: python scripts/eval_screens.py [--thresholds 0.25] [--imgsz 640 --tag canli]
COCO'da cihazın tamamı etiketlidir, ekranı değil. Bu yüzden cihazın bulunup bulunmadığı ölçülür;
sansürlenen bölgenin ekrana ne kadar oturduğu bu veriyle ölçülemez.
Çıktı: results/screen_eval[_<etiket>].json ve .md
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection.paths import read_image  # noqa: E402
from detection.screen import is_screen_like  # noqa: E402
from detection.yolo import SCREEN_CLASSES, YoloDetector, screen_model  # noqa: E402
from evaluation.coco import load_screens  # noqa: E402
from evaluation.detection_metrics import match_with_ignore  # noqa: E402

LABELS = {"tv": "televizyon / monitör", "laptop": "dizüstü", "cell phone": "telefon"}
SIZES = [("küçük (<32 px)", 0, 32), ("orta (32-96 px)", 32, 96), ("büyük (>96 px)", 96, 10 ** 9)]


def evaluate(samples, detect, iou=0.5) -> dict:
    """samples: (görüntü, ScreenImage). detect: cihaz kutuları. Uygulamanın attığı yassı kutular bulunmamış sayılır."""
    groups = {k: [0, 0] for k in (*SCREEN_CLASSES, *(s[0] for s in SIZES))}
    fp = filtered = 0
    for img, item in samples:
        raw = detect(img)
        kept = [b for b in raw if is_screen_like(b)]
        found, f = match_with_ignore(kept, item.boxes, item.ignore, iou)
        filtered += sum(match_with_ignore(raw, item.boxes, item.ignore, iou)[0]) - sum(found)
        fp += f
        for box, cls, ok in zip(item.boxes, item.classes, found):
            size = next(n for n, lo, hi in SIZES if lo <= max(box[2:]) < hi)
            for k in (cls, size):
                groups[k][0] += ok
                groups[k][1] += 1
    tp, total = (sum(groups[c][i] for c in SCREEN_CLASSES) for i in (0, 1))
    return {"found": tp, "total": total, "recall": tp / total if total else 0.0, "false": fp,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "lost_to_shape_filter": filtered,
            "groups": {k: {"found": v[0], "total": v[1]} for k, v in groups.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", default=str(ROOT / "data" / "coco"))
    p.add_argument("--wider", default=str(ROOT / "data" / "wider" / "WIDER_val" / "images"),
                   help="ilgisiz fotoğraflar (etiketsiz); yoksa atlanır")
    p.add_argument("--negatives", type=int, default=300)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.5])
    p.add_argument("--imgsz", type=int, default=960, help="960: fotoğraf ve video, 640: canlı kamera")
    p.add_argument("--model", default=None, help="başka bir ONNX modeli")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    coco = Path(a.coco)
    if not (coco / "instances_val2017.json").exists():
        p.error("COCO verisi yok: python scripts/download_coco_screens.py")
    items = load_screens(coco / "instances_val2017.json")
    samples = [(read_image(coco / "val2017" / i.name), i) for i in items]
    if any(img is None for img, _ in samples):
        p.error("Eksik fotoğraf var: python scripts/download_coco_screens.py")
    others = sorted(Path(a.wider).rglob("*.jpg"))
    others = [read_image(f) for f in random.Random(0).sample(others, min(a.negatives, len(others)))]

    used, rows = YoloDetector(model_path=a.model, imgsz=a.imgsz), []
    default = used.score_threshold
    for img, _ in samples[:3]:
        used.detect(img)
    t0 = time.perf_counter()
    for img, _ in samples[:100]:
        used.detect(img)
    ms = (time.perf_counter() - t0) * 1000 / len(samples[:100])
    for t in a.thresholds:
        det = YoloDetector(score_threshold=t, screen_only=False, session=used.session, imgsz=a.imgsz)
        unrelated = sum(any(is_screen_like(b) for b in det.detect(img)) for img in others)
        rows.append({"threshold": t, **evaluate(samples, det.detect), "unrelated_with_box": unrelated})
        print(rows[-1])
    res = {"images": len(items), "unrelated": len(others), "iou": 0.5, "model": Path(a.model or screen_model()).stem, "imgsz": used.imgsz, "used": default, "ms": ms, "rows": rows}
    out = ROOT / "results" / f"screen_eval{'_' + a.tag if a.tag else ''}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = ["# Ekran tespiti ölçümü (COCO 2017 doğrulama)", "",
          f"Model {res['model']}, giriş {used.imgsz} px. {len(items)} fotoğraf, {rows[0]['total']} ekranlı cihaz. Bulundu: kutular en az 0.5 IoU örtüşüyor. "
          f"Ortalama {ms:.0f} ms/fotoğraf.", "",
          "| Eşik | Bulunan cihaz | Precision | Fazladan kutu | İlgisiz fotoğrafta kutu |", "|---|---|---|---|---|"]
    md += [f"| {r['threshold']}{' (kullanılan)' if r['threshold'] == default else ''} | {r['found']}/{r['total']} "
           f"(%{100 * r['recall']:.1f}) | {r['precision']:.3f} | {r['false']} | {r['unrelated_with_box']}/{len(others)} |"
           for r in rows]
    for r in rows:
        if r["threshold"] == default:
            md += ["", f"Kullanılan eşikte ({default}) türe ve boyuta göre:", "", "| Grup | Bulunan | Oran |", "|---|---|---|"]
            md += [f"| {LABELS.get(k, k)} | {g['found']}/{g['total']} | %{100 * g['found'] / g['total']:.1f} |"
                   for k, g in r["groups"].items() if g["total"]]
            md += ["", f"Modelin bulduğu ama \"çok yassı/uzun\" diye elenen gerçek cihaz: {r['lost_to_shape_filter']}."]
    md += ["", "## Sınırlar", "",
           "- COCO cihazın tamamını etiketler. Sansürlenen bölgenin ekrana ne kadar oturduğu burada ölçülmedi.",
           "- Model COCO'nun eğitim bölümünde eğitildi; bu fotoğrafları görmedi ama türü tanıdık. Başka fotoğraflarda sonuç daha düşük olabilir.",
           "- COCO'da tablet sınıfı ve ekranın açık olup olmadığı bilgisi yok.",
           "- İlgisiz fotoğraflar WIDER Face'ten rastgele seçildi ve etiketsizdir; birkaçında gerçek ekran olabilir."]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
