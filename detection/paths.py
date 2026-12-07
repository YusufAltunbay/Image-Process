"""OpenCV model yükleyicileri (ONNX/XML) Windows'ta ASCII dışı karakterli (ör. 'Masaüstü') mutlak
yolları okuyamaz. Bu yardımcı yolu OpenCV'nin okuyabileceği bir biçime çevirir."""
import os
import shutil
import tempfile
from pathlib import Path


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
