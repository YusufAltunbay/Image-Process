"""Komut satırından video/webcam anonimleştirme.

Örnekler:
  python run_video.py --source 0 --show                 # webcam
  python run_video.py --source in.mp4 --output out.mp4  # dosya
  python run_video.py --source in.mp4 --output out.mp4 --detector yunet+plate  # yüz + plaka
  python run_video.py --blocks 0 --strength 16 --shape rect --feather 0  # eski sabit mozaik
"""
import argparse

from anonymize import anonymize
from detection import get_detector
from detection.video import VideoAnonymizer, process_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Video yolu veya kamera indeksi")
    p.add_argument("--output", default=None)
    p.add_argument("--detector", default="yunet", choices=["yunet", "haar", "plate", "plate-classic", "yunet+plate", "yunet+plate-classic"],
                   help="yunet+plate: yüzler ve plakalar birlikte")
    p.add_argument("--score-threshold", type=float, default=0.45, help="YuNet güven eşiği")
    p.add_argument("--method", default="mosaic")
    p.add_argument("--strength", type=int, default=16,
                   help="Sabit blok boyutu (piksel); yalnızca --blocks 0 iken kullanılır")
    p.add_argument("--blocks", type=int, default=8,
                   help="Yüzün uzun kenarındaki blok sayısı (uyarlanabilir). 0 = sabit --strength")
    p.add_argument("--shape", default="ellipse", choices=["ellipse", "rect"])
    p.add_argument("--feather", type=float, default=0.15,
                   help="Dışa doğru kenar yumuşatma (kutu kenarına oran). 0 = kapalı")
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
    method_kwargs = {"shape": a.shape, "feather": a.feather}
    if a.method == "mosaic":  # blocks yalnızca mozaik içindir
        method_kwargs["blocks"] = a.blocks or None
    anon = VideoAnonymizer(
        get_detector(a.detector, **({"score_threshold": a.score_threshold} if "yunet" in a.detector else {})),
        lambda img, boxes: anonymize(img, boxes, a.method, a.strength, **method_kwargs),
        detect_every=a.detect_every, use_tracker=not a.no_tracker, tracker=a.tracker)
    stats = process_video(source, a.output, anon, show=a.show)
    print(f"{stats['frames']} kare, {stats['fps']:.1f} FPS")


if __name__ == "__main__":
    main()
