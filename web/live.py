"""Canlı kamera: sunucu kamerayı okur, sansürler ve son kareyi bekletir; tarayıcı kareleri tek tek ister.

Üç iş parçacığı birbirini bekletmez:
- okuyucu: kameradan hep en yeni kareyi alır (işleme yavaşsa eski kareler atılır, gecikme birikmez),
- ana: her karede yüz arar (~20 ms), sansürler ve yayınlar,
- arka plan: plaka ve ekran modelleri (~150 ms); buldukları kutular aradaki karelerde takip edilir.

Görüntü kaydedilmez. IDLE_SECONDS boyunca kare istenmezse (sekme kapandı) kamera kendiliğinden kapanır.
"""
import json
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass

import cv2

from anonymize import anonymize
from detection.boxes import clip_box, expand_box, iou, prepare_boxes
from detection.tracking import TemplateTracker
from ui import support
from ui.protection import assess

IDLE_SECONDS = 5
HOLD_FRAMES = 8  # tespit bir yüzü anlık kaçırırsa kutusu bu kadar kare daha takip edilir


@dataclass
class Track:
    kind: str
    box: tuple
    age: int = 0
    tracker: TemplateTracker | None = None

    def follow(self, frame):
        """Kutuyu yeni kareye taşır; takip kaybolursa eski yerinde kalır."""
        ok, b = self.tracker.update(frame)
        if ok:
            self.box = clip_box(b, frame.shape[1], frame.shape[0]) or self.box


def _start_track(kind, box, frame, age=0) -> Track:
    t = Track(kind, box, age, TemplateTracker())
    t.tracker.init(frame, box)
    return t


def _same(a, b) -> bool:
    cx, cy = a[0] + a[2] / 2, a[1] + a[3] / 2
    return iou(a, b) > 0.2 or (b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3])


def _jpeg(img) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Kare kodlanamadı")
    return buf.tobytes()


class LiveSession:
    """detect(kinds, img) -> [(tür, kutu)]; iki iş parçacığından farklı türlerle çağrılır.

    Açık kalacak kişinin yüzü ("open", kişi no) türüyle gelir: sansürlenmez, yalnızca bildirilir.
    """

    def __init__(self, detect, source: int, mirror: bool, settings: dict):
        self.id = uuid.uuid4().hex
        self.source, self.mirror = source, mirror
        self.error = ""
        self._detect = detect
        self._settings = settings
        self._camera = None  # (sıra no, kare)
        self._slow_result = None  # (kare, [(tür, kutu)])
        self._frame = None  # (sıra no, sansürlü, özgün, bilgi)
        self._new = threading.Condition()
        self._stop = threading.Event()
        self._last_request = time.monotonic()
        self._threads = [threading.Thread(target=self._guard, args=(f,), daemon=True)
                         for f in (self._read, self._detect_slow, self._process)]
        for t in self._threads:
            t.start()

    def update(self, settings: dict):
        self._settings = settings

    def _guard(self, work):
        """Bir parça bozulursa hepsi durur: sansürsüz kare gösterilmez."""
        try:
            work()
        except OSError:
            self._fail("Kamera açılamadı. Başka bir uygulama kullanıyor olabilir; "
                       "Gelişmiş ayarlardan başka kamera da seçebilirsin.")
        except Exception as e:
            self._fail(f"Kamera durduruldu: {e}")

    def _fail(self, message: str):
        with self._new:
            if not self._stop.is_set():
                self.error = message
        self._halt()

    def _halt(self):
        self._stop.set()
        with self._new:
            self._frame = None
            self._new.notify_all()

    def _read(self):
        n = 0
        with closing(support.camera_frames(self.source, self.mirror)) as frames:
            for frame in frames:
                if self._stop.is_set():
                    return
                if time.monotonic() - self._last_request > IDLE_SECONDS:
                    self._halt()
                    return
                n += 1
                with self._new:
                    self._camera = (n, frame)
                    self._new.notify_all()
        self._fail("Kamera görüntüsü kesildi.")

    def _next_camera(self, after: int):
        with self._new:
            self._new.wait_for(lambda: self._stop.is_set() or (self._camera and self._camera[0] > after))
            return None if self._stop.is_set() else self._camera

    def _detect_slow(self):
        n = 0
        while (item := self._next_camera(n)) is not None:
            n, frame = item
            kinds = [k for k in self._settings["kinds"] if k != "face"]
            found = self._detect(kinds, frame) if kinds else []
            with self._new:
                self._slow_result = (frame, found)
                self._new.notify_all()

    def _process(self):
        with self._new:  # ilk plaka/ekran araması bitmeden kare yayınlama
            self._new.wait_for(lambda: self._stop.is_set() or self._slow_result)
        n = shown = 0
        avg, last = 0.0, time.perf_counter()  # avg: kare başına ortalama süre
        faces: list[Track] = []
        slow: list[Track] = []
        used, previous = None, None
        while (item := self._next_camera(n)) is not None:
            n, frame = item
            s = self._settings
            faces, known = self._faces(faces, frame, previous) if "face" in s["kinds"] else ([], [])
            result = self._slow_result
            if result is not used:
                used = result
                slow = [_start_track(k, b, result[0]) for k, b in result[1]]
            slow = [t for t in slow if t.kind in s["kinds"]]
            for t in slow:
                t.follow(frame)
            previous = frame

            h, w = frame.shape[:2]
            tracks = faces + slow
            strength, kw = support.call_args(s["method"], s["strength"], **s["options"])
            out = anonymize(frame, prepare_boxes([t.box for t in tracks], w, h, s["expand"]), s["method"], strength, **kw)
            shown += 1
            now = time.perf_counter()
            avg, last = 0.95 * avg + 0.05 * (now - last) if shown > 2 else now - last, now
            with self._new:
                if not self._stop.is_set():
                    self._frame = (shown, out, frame, self._info(s, frame, tracks, known, 1 / max(avg, 1e-6)))
                    self._new.notify_all()

    def _faces(self, old: list[Track], frame, previous) -> tuple[list[Track], list[int]]:
        """(kapatılacak yüzler, bu karede tanınıp açık bırakılan kişilerin numaraları)"""
        found = self._detect(["face"], frame)
        faces = [Track("face", b) for k, b in found if k == "face"]
        known = [(k[1], b) for k, b in found if k != "face"]
        missed = []
        for t in old:
            if t.age >= HOLD_FRAMES or any(_same(t.box, f.box) for f in faces):
                continue
            if any(iou(t.box, b) > 0.5 for _, b in known):  # kaçmadı, tanındı: eski sansür üstünde kalmasın
                continue
            if t.tracker is None:
                t = _start_track("face", t.box, previous)
            t.follow(frame)
            t.age += 1
            missed.append(t)
        return faces + missed, [who for who, _ in known]

    @staticmethod
    def _info(s, frame, tracks, known, fps) -> dict:
        h, w = frame.shape[:2]
        faces = [expand_box(t.box, s["expand"], w, h) for t in tracks if t.kind == "face"]
        return {"width": w, "height": h, "fps": round(fps, 1),
                "counts": {k: sum(t.kind == k for t in tracks) for k in s["kinds"]},
                "people": known,
                "protection": assess([b for b in faces if b], s["method"], s["strength"], **s["options"])}

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def wait_frame(self, after: int, timeout: float = 2.0):
        """`after`dan yeni ilk kare; süre dolarsa veya kamera kapandıysa None."""
        self._last_request = time.monotonic()
        with self._new:
            self._new.wait_for(lambda: self._stop.is_set() or (self._frame and self._frame[0] > after), timeout)
            return self._frame if self._frame and self._frame[0] > after else None

    def stop(self, wait: float = 3.0):
        self._halt()
        for t in self._threads:  # kamera bırakılmadan yenisi açılamaz
            t.join(wait)


def encode(frame, raw: bool) -> tuple[bytes, dict]:
    """Gövde: sansürlü JPEG, raw istenirse hemen ardından özgün JPEG (sınır: split)."""
    n, out, original, info = frame
    body = _jpeg(out)
    return body + (_jpeg(original) if raw else b""), {"X-Result": json.dumps({**info, "n": n, "split": len(body)})}
