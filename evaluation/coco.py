"""COCO etiketlerinden ekranlı cihazları (televizyon/monitör, dizüstü, telefon) okur."""
import json
from dataclasses import dataclass, field

from detection.base import Box
from detection.yolo import SCREEN_CLASSES


@dataclass
class ScreenImage:
    name: str
    boxes: list[Box] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    ignore: list[Box] = field(default_factory=list)    # tek tek ayrılmamış cihaz yığınları (iscrowd)


def load_screens(path) -> list[ScreenImage]:
    """En az bir ekranlı cihaz içeren fotoğraflar. Kutular cihazın tamamıdır; COCO'da ayrı ekran etiketi yoktur."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    # json'daki numaralar 1-90 arasıdır, modelin 0-79 numaralarıyla aynı değildir: adla eşleştir
    names = {c["id"]: c["name"] for c in d["categories"] if c["name"] in SCREEN_CLASSES}
    files, out = {i["id"]: i["file_name"] for i in d["images"]}, {}
    for a in d["annotations"]:
        if a["category_id"] not in names:
            continue
        item = out.setdefault(a["image_id"], ScreenImage(files[a["image_id"]]))
        box = tuple(a["bbox"])
        if a.get("iscrowd"):
            item.ignore.append(box)
        else:
            item.boxes.append(box)
            item.classes.append(names[a["category_id"]])
    return [out[i] for i in sorted(out)]
