from .base import Box, Detector


def get_detector(name: str = "yunet", **kwargs) -> Detector:
    """İsimle tespitçi oluşturur: 'yunet' (önerilen), 'haar', 'plate' (YOLOv9), 'plate-fast', 'plate-classic'
    'screen' (YOLO ile açık bilgisayar/monitör) veya birleşimler ('yunet+plate+screen').
    Birleşimde kwargs yalnızca yüz tespitçisine iletilir."""
    if "+" in name:
        from .plate import CombinedDetector
        parts = name.split("+")
        return CombinedDetector(*(get_detector(p, **({} if p.startswith(("plate", "screen")) else kwargs)) for p in parts))
    if name == "plate":  # eğitilmiş YOLOv9 (önerilen)
        from .plate_yolo import YoloPlateDetector
        return YoloPlateDetector(**kwargs)
    if name == "plate-fast":  # aynı model, tek geçiş: ~4 kat hızlı, eğik plakaları daha çok kaçırır
        from .plate_yolo import YoloPlateDetector
        return YoloPlateDetector(**{"tta": False, **kwargs})
    if name == "plate-classic":  # klasik görüntü işleme (model gerektirmez)
        from .plate import PlateDetector
        return PlateDetector(**kwargs)
    if name in ("yunet", "yunet-fine"):  # -fine: küçük yüzler için büyütülmüş ek arama (fotoğraf)
        from .yunet import YuNetFaceDetector
        return YuNetFaceDetector(**({"fine": True, **kwargs} if name == "yunet-fine" else kwargs))
    if name == "haar":
        from .haar import HaarFaceDetector
        return HaarFaceDetector(**kwargs)
    if name in ("screen", "screen-fast"):  # COCO YOLOv8 (scripts/export_yolo.py); -fast: canlı kamera için küçük giriş
        from .yolo import YoloDetector
        return YoloDetector(**({"imgsz": 640, **kwargs} if name == "screen-fast" else kwargs))
    raise ValueError(f"Bilinmeyen tespitçi: {name}. Seçenekler: yunet, yunet-fine, haar, plate, plate-fast, plate-classic, "
                     "screen, screen-fast, yunet+plate")
