from .base import Box, Detector


def get_detector(name: str = "yunet", **kwargs) -> Detector:
    """İsimle tespitçi oluşturur: 'yunet' (önerilen) veya 'haar'."""
    if name == "yunet":
        from .yunet import YuNetFaceDetector
        return YuNetFaceDetector(**kwargs)
    if name == "haar":
        from .haar import HaarFaceDetector
        return HaarFaceDetector(**kwargs)
    raise ValueError(f"Bilinmeyen tespitçi: {name}. Seçenekler: yunet, haar")
