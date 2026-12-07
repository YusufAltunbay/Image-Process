"""Komut satırından video/webcam anonimleştirme.

Örnekler:
  python run_video.py --source 0 --show                 # webcam
  python run_video.py --source in.mp4 --output out.mp4  # dosya
"""
import argparse

from anonymize import anonymize
from detection import get_detector
from detection.video import VideoAnonymizer, process_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Video yolu veya kamera indeksi")
    p.add_argument("--output", default=None)
    p.add_argument("--detector", default="yunet", choices=["yunet", "haar"])
    p.add_argument("--method", default="mosaic")
    p.add_argument("--strength", type=int, default=16)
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
    anon = VideoAnonymizer(
        get_detector(a.detector),
        lambda img, boxes: anonymize(img, boxes, a.method, a.strength),
        detect_every=a.detect_every, use_tracker=not a.no_tracker, tracker=a.tracker)
    stats = process_video(source, a.output, anon, show=a.show)
    print(f"{stats['frames']} kare, {stats['fps']:.1f} FPS")


if __name__ == "__main__":
    main()
