"""Deney çalıştırıcı: kalite (PSNR/SSIM), yeniden tanıma saldırısı, güvenli eşik, grafikler ve rapor tablosu.

Örnekler:
  python scripts/run_experiments.py --demo                                   # sentetik veriyle hızlı deneme
  python scripts/run_experiments.py --data data/lfw --embedder sface --sface-model models/face_recognition_sface_2021dec.onnx
  python scripts/run_experiments.py --data data/lfw --embedder deepface --expand 0.2 --shape ellipse --feather 0.15
  python scripts/run_experiments.py --data data/lfw/lfw --embedder sface-aligned --box yunet --min-images 2 --max-identities 200 --seed 0
  python scripts/run_experiments.py ... --informed --out results/experiments_lfw   # yöntemi bilen saldırgan (yalnızca yeniden tanıma)
Çıktılar --out klasörüne (varsayılan results/experiments) yazılır.
"""
import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evaluation import (DEFAULT_GRID, ReidAttack, load_identity_folder, markdown_table, pixel_embedder,  # noqa: E402
                        plot_curves, plot_grid, plot_tradeoff, reid_sweep, run_sweep, safe_threshold, summarize)

QUICK_GRID = {"mosaic": [4, 16, 32], "gaussian": [5, 21, 51], "mean": [5, 21, 51], "median": [5, 21, 51],
              "motion": [5, 21, 51], "shuffle": [4, 16, 32]}


def demo_samples(n_ids=20, per_id=3, size=128, seed=0):
    """Sentetik kimlikler (her kimlik kendine özgü desen + gürültü). Yalnızca boru hattını denemek içindir."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_ids):
        base = cv2.resize(rng.integers(0, 256, (7, 7, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
        for _ in range(per_id):
            noisy = np.clip(base.astype(int) + rng.integers(-12, 13, base.shape), 0, 255).astype(np.uint8)
            out.append((noisy, (size // 4, size // 4, size // 2, size // 2), f"demo{i}"))
    return out


DEFAULT_SFACE = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def make_embedder(name, sface_model, yunet_model=None):
    if name == "pixel":
        return pixel_embedder()
    if name == "sface-aligned":
        from evaluation import sface_aligned_embedder
        from detection.paths import cv_safe_path
        for m in (sface_model, yunet_model):
            if not Path(m).exists():
                sys.exit(f"Model bulunamadı: {m}. python scripts/download_models.py çalıştırın.")
        return sface_aligned_embedder(cv_safe_path(sface_model), cv_safe_path(yunet_model))
    if name == "sface":
        from evaluation import sface_embedder
        if not sface_model or not Path(sface_model).exists():
            sys.exit("SFace modeli bulunamadı. İndirin: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface "
                     "(face_recognition_sface_2021dec.onnx) ve --sface-model ile yolunu verin.")
        from detection.paths import cv_safe_path
        return sface_embedder(cv_safe_path(sface_model))
    if name == "deepface":
        from evaluation import deepface_embedder
        try:
            import deepface  # noqa: F401
        except ImportError:
            sys.exit("DeepFace kurulu değil: pip install deepface (TensorFlow getirir). Alternatif: --embedder sface")
        return deepface_embedder()
    sys.exit(f"Bilinmeyen embedder: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", help="data/<kimlik>/*.jpg yapısında klasör")
    p.add_argument("--demo", action="store_true", help="sentetik veri + pixel embedder")
    p.add_argument("--embedder", default="pixel", choices=["pixel", "sface", "sface-aligned", "deepface"])
    p.add_argument("--sface-model", default=str(DEFAULT_SFACE))
    p.add_argument("--yunet-model", default=str(DEFAULT_YUNET))
    p.add_argument("--box", default="center", choices=["center", "yunet"],
                   help="yüz kutusu: center = ortadaki %%50 kare, yunet = YuNet ile tespit")
    p.add_argument("--min-images", type=int, default=1, help="bundan az görüntüsü olan kimlikler alınmaz")
    p.add_argument("--max-identities", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="kimlik seçimi için karıştırma tohumu")
    p.add_argument("--expand", type=float, default=0.2, help="kutu genişletme (tespit modülündeki ile aynı olsun)")
    p.add_argument("--shape", default="rect", choices=["rect", "ellipse"])
    p.add_argument("--feather", type=float, default=0.0)
    p.add_argument("--max-relative", type=float, default=0.1, help="güvenli eşik: tanıma oranı, taban çizgisinin en fazla bu kadarı")
    p.add_argument("--quick", action="store_true", help="küçük şiddet ızgarası")
    p.add_argument("--methods", nargs="+", choices=list(DEFAULT_GRID), help="yalnızca bu yöntemler")
    p.add_argument("--informed", action="store_true",
                   help="saldırgan galerisini de aynı yöntemle anonimleştirir; reid_informed.csv ve safe_threshold_informed.csv yazar")
    p.add_argument("--max-quality-images", type=int, default=40)
    p.add_argument("--out", default=str(ROOT / "results" / "experiments"))
    a = p.parse_args()

    if a.demo:
        samples, a.embedder = demo_samples(), "pixel"
    elif a.data:
        if not Path(a.data).is_dir():
            sys.exit(f"Veri klasörü bulunamadı: {a.data} (beklenen yapı: <klasör>/<kimlik>/*.jpg)")
        box_fn = None
        if a.box == "yunet":
            from evaluation import yunet_box_fn
            from detection.paths import cv_safe_path
            box_fn = yunet_box_fn(cv_safe_path(a.yunet_model))
        samples = load_identity_folder(a.data, min_images=a.min_images, max_identities=a.max_identities,
                                       box_fn=box_fn, shuffle_seed=a.seed)
    else:
        sys.exit("--data <klasör> veya --demo verin")
    if not samples:
        sys.exit("Örnek bulunamadı")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = QUICK_GRID if a.quick else DEFAULT_GRID
    grid = {m: s for m, s in grid.items() if not a.methods or m in a.methods}
    kw = {m: {"shape": a.shape, "feather": a.feather} for m in grid}
    print(f"{len(samples)} görüntü, {len({s[2] for s in samples})} kimlik, embedder={a.embedder}")

    if a.informed:
        r = reid_sweep(ReidAttack(samples, make_embedder(a.embedder, a.sface_model, a.yunet_model)), grid,
                       expand=a.expand, method_kwargs=kw, informed=True)
        r.to_csv(out / "reid_informed.csv", index=False)
        th = safe_threshold(r, a.max_relative)
        th.to_csv(out / "safe_threshold_informed.csv", index=False)
        print(th.to_string(index=False))
        return

    # 1) Kalite
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(samples))[: a.max_quality_images]
    q = run_sweep([(samples[i][0], [samples[i][1]]) for i in idx], grid, expand=a.expand, method_kwargs=kw)
    qs = summarize(q)
    assert (q["leak_px"] == 0).all(), "Kutu dışında piksel değişti (sızıntı)!"
    q.to_csv(out / "quality.csv", index=False)
    qs.to_csv(out / "quality_summary.csv", index=False)

    # 2) Yeniden tanıma
    attack = ReidAttack(samples, make_embedder(a.embedder, a.sface_model, a.yunet_model))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = reid_sweep(attack, grid, expand=a.expand, method_kwargs=kw)
    warn_text = "; ".join(str(x.message) for x in w)
    r.to_csv(out / "reid.csv", index=False)
    th = safe_threshold(r, a.max_relative)
    th.to_csv(out / "safe_threshold.csv", index=False)

    # 3) Grafikler
    joined = r.merge(qs[["method", "strength", "ssim_in", "psnr_in", "ms"]], on=["method", "strength"])
    plot_curves(r, "rank1", "yeniden tanıma (rank-1)", "Şiddete göre yeniden tanıma oranı", out / "curves_rank1.png",
                hline=attack.chance, hline_label="şans", ylim=(0, 1.05))
    plot_curves(qs, "ssim_in", "SSIM (kutu içi)", "Şiddete göre görüntü benzerliği (kutu içi SSIM)", out / "curves_ssim.png")
    plot_tradeoff(joined, "ssim_in", "rank1", "SSIM (kutu içi) → yüksek = görüntü daha az bozulur",
                  "yeniden tanıma (rank-1) → düşük = daha korunmuş", "Gizlilik–kalite dengesi", out / "tradeoff.png",
                  hline=attack.chance, hline_label="şans")
    img, box, _ = samples[0]
    show = {m: ([s[0], s[len(s) // 2], s[-1]] if len(s) > 3 else s) for m, s in grid.items()}
    plot_grid(img, box, show, out / "grid.png", expand=a.expand, shape=a.shape, feather=a.feather)

    # 4) Rapor
    base = r["baseline_rank1"].iloc[0]
    md = [f"# Deney sonuçları", "",
          f"- Görüntü: {len(samples)}, kimlik: {len(attack.ids)}, sorgu: {r['n_probes'].iloc[0]}, embedder: `{a.embedder}`",
          f"- Kutu: {a.box}, genişletme: {a.expand}, şekil: {a.shape}, feather: {a.feather}",
          f"- Taban çizgisi rank-1 (anonimleştirmesiz): {base:.3f}, şans düzeyi: {attack.chance:.3f}",
          f"- Güvenli eşik ölçütü: relative ≤ {a.max_relative} ve daha büyük tüm şiddetlerde de sağlanır",
          f"- Gömme hatası (n_failed) toplamı: {int(r['n_failed'].sum())}"]
    if warn_text:
        md += ["", f"> **Uyarı:** {warn_text}"]
    if a.embedder == "pixel":
        md += ["", "> **Not:** `pixel` embedder gerçek bir yüz tanıma modeli değildir; sonuçlar yalnızca boru hattını doğrular."]
    md += ["", "## Güvenli eşik", "", markdown_table(th),
           "", "## Yeniden tanıma", "", markdown_table(r[["method", "strength", "rank1", "rank5", "relative", "n_failed"]]),
           "", "## Kalite (ortalama)", "", markdown_table(qs[["method", "strength", "psnr_in", "ssim_in", "ssim_full", "ms"]]),
           "", "![](curves_rank1.png)", "![](curves_ssim.png)", "![](tradeoff.png)", "![](grid.png)"]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Tamam -> {out}")
    print(th.to_string(index=False))


if __name__ == "__main__":
    main()
