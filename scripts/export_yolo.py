"""COCO YOLOv8n ağırlığını ONNX'e çevirip models/yolov8n.onnx olarak kaydeder.

Tek seferlik iş; ultralytics yalnızca burada gerekir (AGPL-3.0, çalışma zamanında kullanılmaz):
    pip install ultralytics onnx
    python scripts/export_yolo.py
Ağırlık (yolov8n.pt) ultralytics tarafından ilk çalıştırmada internetten indirilir.
"""
import shutil
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main(weights: str = "yolov8n.pt", imgsz: int = 640):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil: pip install ultralytics onnx")
    onnx_path = Path(YOLO(weights).export(format="onnx", imgsz=imgsz, opset=12, simplify=False))
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / "yolov8n.onnx"
    shutil.copyfile(onnx_path, target)
    print(f"Kaydedildi: {target}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
