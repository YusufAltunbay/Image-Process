from .base import Box, Detector


def get_detector(name: str = "yunet", **kwargs) -> Detector:
    """İsimle tespitçi oluşturur: 'yunet' (önerilen), 'haar', 'plate' (YOLOv9), 'plate-classic'
    veya birleşimler ('yunet+plate').
    Birleşimde kwargs yalnızca yüz tespitçisine iletilir."""
    if "+" in name:
        from .plate import CombinedDetector
        parts = name.split("+")
        return CombinedDetector(*(get_detector(p, **({} if p.startswith("plate") else kwargs)) for p in parts))
    if name == "plate":  # eğitilmiş YOLOv9 (önerilen)
        from .plate_yolo import YoloPlateDetector
        return YoloPlateDetector(**kwargs)
    if name == "plate-classic":  # klasik görüntü işleme (model gerektirmez)
        from .plate import PlateDetector
        return PlateDetector(**kwargs)
    if name == "yunet":
        from .yunet import YuNetFaceDetector
        return YuNetFaceDetector(**kwargs)
    if name == "haar":
        from .haar import HaarFaceDetector
        return HaarFaceDetector(**kwargs)
    raise ValueError(f"Bilinmeyen tespitçi: {name}. Seçenekler: yunet, haar, plate, plate-classic, yunet+plate")
