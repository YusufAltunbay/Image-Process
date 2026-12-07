"""WIDER Face etiket dosyası okuyucu.

Format (wider_face_val_bbx_gt.txt):
    0--Parade/0_Parade_marchingband_1_465.jpg
    3
    x y w h blur expression illumination invalid occlusion pose
    ...
Yüz sayısı 0 ise ardından tek satır sıfır gelir.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WiderFace:
    box: tuple[int, int, int, int]
    blur: int
    occlusion: int
    invalid: int


@dataclass
class WiderImage:
    path: str
    faces: list[WiderFace] = field(default_factory=list)


def parse_wider_annotations(txt_path: str | Path) -> list[WiderImage]:
    lines = [l.strip() for l in Path(txt_path).read_text().splitlines() if l.strip()]
    images, i = [], 0
    while i < len(lines):
        img = WiderImage(lines[i])
        n = int(lines[i + 1])
        i += 2
        for line in lines[i:i + max(n, 1)]:
            v = [int(t) for t in line.split()[:10]]
            if n > 0:
                img.faces.append(WiderFace((v[0], v[1], v[2], v[3]), blur=v[4], occlusion=v[8], invalid=v[7]))
        i += max(n, 1)
        images.append(img)
    return images


def split_gt(faces: list[WiderFace], min_size: int = 10):
    """Değerlendirilecek ve yok sayılacak kutular. Geçersiz (invalid) ve çok küçük
    yüzler yok sayılır: bunlarla eşleşen tespitler yanlış pozitif sayılmaz."""
    keep, ignore = [], []
    for f in faces:
        w, h = f.box[2], f.box[3]
        (ignore if f.invalid or w <= 0 or h <= 0 or max(w, h) < min_size else keep).append(f.box)
    return keep, ignore
