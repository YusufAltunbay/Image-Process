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
    if name == "yunet":
        from .yunet import YuNetFaceDetector
        return YuNetFaceDetector(**kwargs)
    if name == "haar":
        from .haar import HaarFaceDetector
        return HaarFaceDetector(**kwargs)
    if name == "screen":  # COCO YOLOv8n: laptop + tv (monitör); models/yolov8n.onnx (scripts/export_yolo.py)
        from .yolo import YoloDetector
        return YoloDetector(**kwargs)
    raise ValueError(f"Bilinmeyen tespitçi: {name}. Seçenekler: yunet, haar, plate, plate-fast, plate-classic, "
                     "screen, yunet+plate")
