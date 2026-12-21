"""Açık kalacak kişiler: referans fotoğraflar ve bunlarla yüz tanıma (detection/identity.py).

Fotoğrafın kendisi saklanmaz; yalnızca yüz gömmesi ve küçük bir yüz resmi, o da yalnızca bellekte durur.
"""
import base64
import threading
import uuid

import cv2

from detection.boxes import iou
from detection.identity import DEFAULT_THRESHOLD, ExemptFaceDetector, FaceMatcher
from detection.yunet import YuNetFaceDetector

MAX_PEOPLE = 20
REUSE_FRAMES = 4  # canlıda yüzler yerindeyse tanıma sonucu bu kadar kare daha kullanılır


def _thumb(img, row) -> str:
    """Seçilen yüzün küçük resmi: fotoğrafta birden çok yüz varsa hangisinin alındığı görülsün."""
    x, y, w, h = (float(v) for v in row[:4])
    side, cx, cy = max(w, h) * 1.3, x + w / 2, y + h / 2
    x1, y1 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
    crop = cv2.resize(img[y1:int(cy + side / 2), x1:int(cx + side / 2)], (88, 88), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        raise ValueError("Yüz resmi oluşturulamadı.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class LiveFaces:
    """Canlı kamera için tespitçi: yüzü her karede arar, tanımayı (yüz başına ~7 ms) her karede yapmaz.

    Yüz sayısı değişirse ya da bir yüz yerinden oynarsa hemen yeniden tanır; yeni gelen yüz bu yüzden açık kalmaz.
    """

    def __init__(self, detector: ExemptFaceDetector):
        self._yunet, self._detector = detector.face_detector, detector
        detector.face_detector = self  # analyze() aynı kareyi ikinci kez aramasın
        self._rows, self._known, self._age = [], None, 0

    def detect_rows(self, _img):
        return self._rows

    def analyze(self, img, reset=False) -> dict:
        self._rows = self._yunet.detect_rows(img)
        h, w = img.shape[:2]
        boxes = [b for b in (YuNetFaceDetector.row_box(r, w, h) for r in self._rows) if b]
        r = None if reset or self._age >= REUSE_FRAMES else self._reuse(boxes)
        self._age = 0 if r is None else self._age + 1
        self._known = r or self._detector.analyze(img, reset=reset)
        return self._known

    def _reuse(self, boxes) -> dict | None:
        if self._known is None:
            return None
        old = [(b, None) for b in self._known["censor"]]
        old += [(b, (s, p)) for (b, s), p in zip(self._known["exempt"], self._known["exempt_people"])]
        if len(old) != len(boxes):
            return None
        r = {"censor": [], "exempt": [], "exempt_people": []}
        for b in boxes:
            match = [who for o, who in old if iou(b, o) > 0.1]
            near = [who for o, who in old if iou(b, o) > 0.6]
            if len(match) != 1 or len(near) != 1:  # yer değiştirmiş ya da iç içe yüzler: yeniden tanı
                return None
            if near[0] is None:
                r["censor"].append(b)
            else:
                r["exempt"].append((b, near[0][0]))
                r["exempt_people"].append(near[0][1])
        return r


class People:
    def __init__(self):
        self.threshold = DEFAULT_THRESHOLD
        self.same_person = False
        self._people: list[dict] = []  # {id, name, ref, thumb, faces}
        self._version = 0
        self._lock = threading.Lock()
        self._cache: dict[str, tuple] = {}  # kullanım yeri -> (sürüm, tespitçi)
        self._use_locks = {"photo": threading.Lock(), "live": threading.Lock()}

    def info(self) -> dict:
        with self._lock:
            return {"people": [{k: p[k] for k in ("id", "name", "thumb", "faces")} for p in self._people],
                    "threshold": self.threshold, "same_person": self.same_person}

    def add(self, img, name: str):
        """Fotoğraftaki en büyük yüzü yeni kişi olarak ekler. Uygun yüz yoksa ValueError."""
        matcher = FaceMatcher(YuNetFaceDetector())
        faces, _ = matcher.add_reference(img)
        row = max(matcher.detector.detect_rows(img), key=lambda r: float(r[2]) * float(r[3]))
        person = {"id": uuid.uuid4().hex, "name": name, "ref": matcher.refs[0], "thumb": _thumb(img, row), "faces": faces}
        with self._lock:
            if len(self._people) >= MAX_PEOPLE:
                raise ValueError(f"En fazla {MAX_PEOPLE} fotoğraf eklenebilir.")
            self._people.append(person)
            self._version += 1

    def remove(self, person_id: str):
        with self._lock:
            self._people = [p for p in self._people if p["id"] != person_id]
            self._version += 1

    def configure(self, threshold: float, same_person: bool):
        with self._lock:
            self.threshold, self.same_person = threshold, same_person
            self._version += 1

    def build(self) -> ExemptFaceDetector | None:
        """Şimdiki kişilerle yeni bir tespitçi; kimse eklenmemişse None. Sonraki değişikliklerden etkilenmez."""
        with self._lock:
            refs, same, threshold = [p["ref"] for p in self._people], self.same_person, self.threshold
        if not refs:
            return None
        matcher = FaceMatcher(YuNetFaceDetector())
        matcher.refs, matcher.owner = refs, [0 if same else i for i in range(len(refs))]
        return ExemptFaceDetector(matcher.detector, matcher, threshold=threshold)

    def find(self, use: str, img, reset: bool) -> tuple[list, list] | None:
        """(kapatılacak kutular, [(açık kalacak kutu, kişi no)]); kimse eklenmemişse None.

        use: 'photo' | 'live' — her birinin kendi tespitçisi ve karar belleği vardır.
        """
        with self._use_locks[use]:
            version = self._version
            if self._cache.get(use, (None,))[0] != version:
                built = self.build()
                self._cache[use] = (version, LiveFaces(built) if built and use == "live" else built)
            detector = self._cache[use][1]
            if detector is None:
                return None
            r = detector.analyze(img, reset=reset)
            return r["censor"], [(box, who) for (box, _), who in zip(r["exempt"], r["exempt_people"])]
