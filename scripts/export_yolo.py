"""COCO YOLOv8s ağırlığını ONNX'e çevirip models/yolov8s.onnx (45 MB) olarak kaydeder.

Tek seferlik iş; ultralytics yalnızca burada gerekir (AGPL-3.0, çalışma zamanında kullanılmaz):
    pip install ultralytics onnx
    python scripts/export_yolo.py
Ağırlık (yolov8s.pt, 23 MB) ultralytics tarafından ilk çalıştırmada internetten indirilir.
Giriş boyutu serbest bırakılır: aynı dosya fotoğrafta 960, canlı kamerada 640 pikselle çalışır.
"""
import shutil
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main(weights: str = "yolov8s.pt"):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil: pip install ultralytics onnx")
    onnx_path = Path(YOLO(weights).export(format="onnx", imgsz=640, opset=12, simplify=False, dynamic=True))
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / f"{Path(weights).stem}.onnx"
    shutil.copyfile(onnx_path, target)
    print(f"Kaydedildi: {target}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
