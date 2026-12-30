"""Komut satırından video/webcam anonimleştirme.

Örnekler:
  python run_video.py --source 0 --show                 # webcam
  python run_video.py --source in.mp4 --output out.mp4  # dosya
  python run_video.py --source in.mp4 --output out.mp4 --detector yunet+plate  # yüz + plaka
  python run_video.py --blocks 0 --strength 16 --shape rect --feather 0  # eski sabit mozaik
"""
import argparse

from anonymize import METHODS, anonymize
from anonymize.params import call_args
from detection import get_detector
from detection.video import VideoAnonymizer, process_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Video yolu veya kamera indeksi")
    p.add_argument("--output", default=None)
    p.add_argument("--detector", default="yunet", choices=["yunet", "haar", "plate", "plate-fast", "plate-classic",
                                                                "yunet+plate", "yunet+plate-fast", "yunet+plate-classic"],
                   help="yunet+plate: yüzler ve plakalar birlikte; -fast: tek geçiş, daha hızlı")
    p.add_argument("--exempt", nargs="+", metavar="FOTO", default=None,
                   help="Bu kişiyi sansürleme: referans fotoğraf(lar) (kalan herkes sansürlenir). YuNet gerekir")
    p.add_argument("--exempt-same-person", action="store_true",
                   help="--exempt fotoğrafları AYNI kişinin (varsayılan: her fotoğraf ayrı kişi, hepsi açık bırakılır)")
    p.add_argument("--exempt-threshold", type=float, default=0.40,
                   help="Kişi eşleşme eşiği (kosinüs; yüksek = daha temkinli, daha az yüz açık kalır)")
    p.add_argument("--screens", action="store_true",
                   help="Açık bilgisayar/monitör (laptop, tv) kutularını da sansürle (models/yolov8s.onnx gerekir)")
    p.add_argument("--score-threshold", type=float, default=0.45, help="YuNet güven eşiği")
    p.add_argument("--method", default="mosaic", choices=sorted(METHODS))
    p.add_argument("--strength", type=float, default=None,
                   help="Mozaik/karıştırma: blok boyutu (px); filtreler/hareket: çekirdek/uzunluk (px); "
                        "adaptive: kutunun kısa kenarına oran (0.05-0.6). Varsayılan: 16 (adaptive için 0.2). "
                        "Mozaikte yalnızca --blocks 0 iken kullanılır")
    p.add_argument("--blocks", type=int, default=8,
                   help="Yüzün uzun kenarındaki blok sayısı (uyarlanabilir). 0 = sabit --strength")
    p.add_argument("--shape", default="ellipse", choices=["ellipse", "rect"])
    p.add_argument("--feather", type=float, default=0.15,
                   help="Dışa doğru kenar yumuşatma (kutu kenarına oran). 0 = kapalı")
    p.add_argument("--expand", type=float, default=0.2, help="tespit kutusunu oransal büyütme (0.2 = %%20)")
    p.add_argument("--base", default="gaussian", choices=["mosaic", "gaussian", "mean", "median", "motion", "shuffle"],
                   help="--method adaptive iken altta yatan yöntem")
    p.add_argument("--impl", default="cv", choices=["cv", "manual"], help="filtre/hareket gerçeklemesi")
    p.add_argument("--angle", type=float, default=0.0, help="hareket bulanıklığı açısı (derece)")
    p.add_argument("--seed", type=int, default=None,
                   help="piksel karıştırma tohumu. Verilmezse rastgele; tohumu bilen karıştırmayı geri alabilir")
    p.add_argument("--detect-every", type=int, default=5)
    p.add_argument("--tracker", default="template", choices=["template", "mil", "csrt", "kcf"])
    p.add_argument("--no-tracker", action="store_true")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    source = int(a.source) if a.source.isdigit() else a.source
    if not a.output and not a.show:
        a.show = True  # çıktı dosyası yoksa sonucu en azından ekranda göster
    if a.show:
        print("Pencere açılıyor... Çıkmak için pencere seçiliyken 'q' tuşuna basın.")
    strength = a.strength if a.strength is not None else (0.2 if a.method == "adaptive" else 16)
    if a.method == "adaptive" and not 0 < strength <= 1:
        p.error("--method adaptive için --strength kutunun kısa kenarına orandır (örn. 0.2)")
    s_arg, method_kwargs = call_args(a.method, strength, shape=a.shape, feather=a.feather, impl=a.impl,
                                     blocks=(a.blocks or None) if a.method == "mosaic" else None,
                                     angle=a.angle, seed=a.seed, base=a.base)
    try:
        detector = get_detector(a.detector + ("+screen" if a.screens else ""),
                                **({"score_threshold": a.score_threshold} if "yunet" in a.detector else {}))
        if a.exempt:
            from detection.identity import FaceMatcher, exempt_detector
            from detection.paths import read_image
            from detection.yunet import YuNetFaceDetector
            matcher = FaceMatcher(YuNetFaceDetector())
            for i, path in enumerate(a.exempt):
                ref = read_image(path)
                if ref is None:
                    p.error(f"Referans fotoğraf okunamadı: {path}")
                try:
                    n, _ = matcher.add_reference(ref, 0 if a.exempt_same_person else i)
                except ValueError as e:
                    p.error(f"{path}: {e}")
                print(f"Referans: {path} ({n} yüz{', en büyüğü alındı' if n > 1 else ''})")
            detector = exempt_detector(detector, matcher, threshold=a.exempt_threshold)
    except (FileNotFoundError, ValueError) as e:
        p.error(str(e))
    anon = VideoAnonymizer(
        detector,
        lambda img, boxes: anonymize(img, boxes, a.method, s_arg, **method_kwargs),
        detect_every=a.detect_every, expand=a.expand, use_tracker=not a.no_tracker, tracker=a.tracker)
    try:
        stats = process_video(source, a.output, anon, show=a.show)
    except OSError as e:
        p.error(f"{e}")
    print(f"{stats['frames']} kare, {stats['fps']:.1f} FPS")


if __name__ == "__main__":
    main()
