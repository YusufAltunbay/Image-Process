"""Kutu yardımcıları: genişletme, kırpma, IoU ve çakışan kutuları birleştirme (NMS)."""
from .base import Box


def clip_box(box: Box, width: int, height: int) -> Box | None:
    """Kutuyu görüntü sınırlarına kırpar; tamamen dışarıdaysa None döner."""
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def expand_box(box: Box, ratio: float, width: int, height: int) -> Box | None:
    """Kutuyu her yönde oransal büyütür (ratio=0.2 → %20). Saç/çene/kulak gibi
    tanımlayıcı bölgelerin de gizlenmesi için önerilir."""
    x, y, w, h = box
    dx, dy = int(round(w * ratio / 2)), int(round(h * ratio / 2))
    return clip_box((x - dx, y - dy, w + 2 * dx, h + 2 * dy), width, height)


def iou(a: Box, b: Box) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def merge_overlapping(boxes: list[Box], iou_threshold: float = 0.4) -> list[Box]:
    """Çakışan kutuları (aynı yüzün tekrarlı tespitleri) tek kutuda birleştirir.
    Mahremiyet için seçilen kutu ikisinin birleşimini kapsar (güvenli taraf)."""
    merged: list[Box] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        for i, m in enumerate(merged):
            if iou(box, m) >= iou_threshold:
                x1, y1 = min(box[0], m[0]), min(box[1], m[1])
                x2 = max(box[0] + box[2], m[0] + m[2])
                y2 = max(box[1] + box[3], m[1] + m[3])
                merged[i] = (x1, y1, x2 - x1, y2 - y1)
                break
        else:
            merged.append(box)
    return merged


def prepare_boxes(boxes: list[Box], width: int, height: int, expand: float = 0.2,
                  iou_threshold: float = 0.4) -> list[Box]:
    """Tespitten gelen ham kutuları anonimleştirmeye hazırlar: birleştir → genişlet → kırp."""
    out = []
    for b in merge_overlapping(boxes, iou_threshold):
        e = expand_box(b, expand, width, height)
        if e is not None:
            out.append(e)
    return out
