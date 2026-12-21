"""Canlı kamera: sunucu kamerayı okur, sansürler ve son kareyi bekletir; tarayıcı kareleri tek tek ister.

Görüntü kaydedilmez. IDLE_SECONDS boyunca kare istenmezse (sekme kapandı) kamera kendiliğinden kapanır.
"""
import json
import threading
import time
import uuid
from contextlib import closing

import cv2

from anonymize import anonymize
from detection.boxes import expand_box
from detection.video import VideoAnonymizer
from ui import support
from ui.protection import assess

IDLE_SECONDS = 5


def _jpeg(img) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Kare kodlanamadı")
    return buf.tobytes()


class LiveSession:
    """detect(kinds, img) -> [(tür, kutu)]"""

    def __init__(self, detect, source: int, mirror: bool, settings: dict):
        self.id = uuid.uuid4().hex
        self.source, self.mirror = source, mirror
        self.error = ""
        self._detect_kinds = detect
        self._settings = settings
        self._changed = False
        self._found: list = []
        self._frame = None  # (sıra no, sansürlü, özgün, bilgi)
        self._new = threading.Condition()
        self._stop = threading.Event()
        self._last_request = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # VideoAnonymizer'ın beklediği tespitçi arayüzü
    def detect(self, img):
        self._found = self._detect_kinds(self._settings["kinds"], img)
        return [b for _, b in self._found]

    def _anonymize(self, frame, boxes):
        s = self._settings
        strength, kw = support.call_args(s["method"], s["strength"], **s["options"])
        return anonymize(frame, boxes, s["method"], strength, **kw)

    def update(self, settings: dict):
        self._settings, self._changed = settings, True

    def _info(self, frame, fps) -> dict:
        s, (h, w) = self._settings, frame.shape[:2]
        faces = [expand_box(b, s["expand"], w, h) for k, b in self._found if k == "face"]
        counts = {k: sum(kind == k for kind, _ in self._found) for k in s["kinds"]}
        return {"width": w, "height": h, "fps": round(fps, 1), "counts": counts,
                "protection": assess([b for b in faces if b], s["method"], s["strength"], **s["options"])}

    def _run(self):
        try:
            va = VideoAnonymizer(self, self._anonymize)
            n, avg, last = 0, 0.0, time.perf_counter()  # avg: kare başına ortalama süre
            with closing(support.camera_frames(self.source, self.mirror)) as frames:
                for frame in frames:
                    if self._stop.is_set():
                        break
                    if time.monotonic() - self._last_request > IDLE_SECONDS:
                        break
                    if self._changed:  # yeni ayar: beklemeden yeniden ara
                        self._changed, va.frame_idx = False, 0
                    va.expand, va.detect_every = self._settings["expand"], self._settings["detect_every"]
                    out = va.process(frame)
                    n += 1
                    now = time.perf_counter()
                    avg, last = 0.95 * avg + 0.05 * (now - last) if n > 2 else now - last, now
                    with self._new:
                        self._frame = (n, out, frame, self._info(frame, 1 / max(avg, 1e-6)))
                        self._new.notify_all()
                else:
                    self.error = "Kamera görüntüsü kesildi."
        except OSError:
            self.error = "Kamera açılamadı. Başka bir uygulama kullanıyor olabilir; Gelişmiş ayarlardan başka kamera da seçebilirsin."
        except Exception as e:  # tespit bozulduysa sansürsüz kare gösterme, dur
            self.error = f"Kamera durduruldu: {e}"
        finally:
            self._stop.set()
            with self._new:
                self._frame = None
                self._new.notify_all()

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
        self._stop.set()
        with self._new:
            self._new.notify_all()
        self._thread.join(wait)  # kamera bırakılmadan yenisi açılamaz


def encode(frame, raw: bool) -> tuple[bytes, dict]:
    """Gövde: sansürlü JPEG, raw istenirse hemen ardından özgün JPEG (sınır: split)."""
    n, out, original, info = frame
    body = _jpeg(out)
    return body + (_jpeg(original) if raw else b""), {"X-Result": json.dumps({**info, "n": n, "split": len(body)})}
