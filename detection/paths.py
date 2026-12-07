"""OpenCV model yükleyicileri (ONNX/XML) Windows'ta ASCII dışı karakterli (ör. 'Masaüstü') mutlak
yolları okuyamaz. Bu yardımcı yolu OpenCV'nin okuyabileceği bir biçime çevirir."""
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np


def cv_safe_path(path) -> str:
    """ASCII yol döner: yol zaten ASCII ise aynen; değilse çalışma dizinine göreli yol (ASCII ise);
    o da olmazsa dosya geçici dizine (ASCII) kopyalanır."""
    path = Path(path)
    s = str(path)
    if s.isascii():
        return s
    try:
        rel = os.path.relpath(path)
        if rel.isascii():
            return rel
    except ValueError:  # farklı sürücü
        pass
    dst_dir = Path(tempfile.gettempdir()) / "privacy_protect_models"
    dst_dir.mkdir(exist_ok=True)
    dst = dst_dir / path.name
    if not dst.exists() or dst.stat().st_size != path.stat().st_size:
        shutil.copyfile(path, dst)
    return str(dst) if str(dst).isascii() else s


def read_image(path):
    """cv2.imread yerine: ASCII dışı yollarda (ör. 'Masaüstü') da çalışır. Okunamazsa None."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
