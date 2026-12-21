from .base import Box, Detector


def get_detector(name: str = "yunet", **kwargs) -> Detector:
    """İsimle tespitçi oluşturur: 'yunet' (önerilen), 'haar' veya 'yolo' (laptop/monitör).

    'yunet+yolo' gibi birleşik isimler kutuları birleştirir; kwargs ilk tespitçiye gider."""
    if "+" in name:  # örn. 'yunet+yolo': kutuları birleştirir
        from .multi import MultiDetector
        first, *rest = (n.strip() for n in name.split("+"))
        return MultiDetector(get_detector(first, **kwargs), *(get_detector(n) for n in rest))  # kwargs: ilk tespitçiye
    if name == "yunet":
        from .yunet import YuNetFaceDetector
        return YuNetFaceDetector(**kwargs)
    if name == "haar":
        from .haar import HaarFaceDetector
        return HaarFaceDetector(**kwargs)
    if name == "yolo":
        from .yolo import YoloDetector
        return YoloDetector(**kwargs)
    raise ValueError(f"Bilinmeyen tespitçi: {name}. Seçenekler: yunet, haar, yolo")
