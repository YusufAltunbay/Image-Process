"""Tespit modellerini models/ klasörüne indirir.

Kullanım:  python scripts/download_models.py
"""
from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = {
    "haarcascade_frontalface_default.xml":
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml",
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    # open-image-models (MIT): https://github.com/ankandrew/open-image-models
    "yolo-v9-t-640-license-plates-end2end.onnx":
        "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx",
}


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        target = MODELS_DIR / name
        if target.exists():
            print(f"[var]    {name}")
            continue
        print(f"[indir]  {name}")
        urlretrieve(url, target)
    print("Tamam.")


if __name__ == "__main__":
    main()
