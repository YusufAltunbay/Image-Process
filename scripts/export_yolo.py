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

STATE_LAYERS = {6: "feat16", 9: "feat32"}  # detection/screen_state.py'nin okuduğu iç katmanlar
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def add_state_outputs(path):
    """Açık/kapalı ekran ayrımı için iki iç katmanı modelin çıktılarına ekler (ek hesap yapılmaz)."""
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(path))
    have = {o.name for o in m.graph.output}
    for layer, name in STATE_LAYERS.items():
        if name in have:
            continue
        node = next(n for n in m.graph.node if n.name == f"/model.{layer}/cv2/act/Mul")
        m.graph.node.append(helper.make_node("Identity", [node.output[0]], [name], name=name))
        m.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    onnx.save(m, str(path))


def main(weights: str = "yolov8s.pt"):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil: pip install ultralytics onnx")
    onnx_path = Path(YOLO(weights).export(format="onnx", imgsz=640, opset=12, simplify=False, dynamic=True))
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / f"{Path(weights).stem}.onnx"
    shutil.copyfile(onnx_path, target)
    add_state_outputs(target)
    print(f"Kaydedildi: {target}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
