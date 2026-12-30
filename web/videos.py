"""Yüklenen videolar ve arka planda sansürleme işi.

Videolar geçici klasörde durur. En son MAX_VIDEOS tanesi saklanır; eskiyenler ve kapanışta hepsi silinir.
"""
import atexit
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2

from ui.support import anonymize_video, has_audio, reencode_h264

MAX_VIDEOS = 2
PREFIX = "mahremiyet_video_"
_job_lock = threading.Lock()  # aynı anda tek video işlenir (işlemci dolmasın)


class Cancelled(Exception):
    pass


class Video:
    def __init__(self, name: str):
        self.id = uuid.uuid4().hex
        self.name = name
        self.dir = Path(tempfile.mkdtemp(prefix=PREFIX))
        self.source = self.dir / ("kaynak" + (Path(name).suffix.lower() if Path(name).suffix[1:].isalnum() else ".mp4"))
        self.state = "ready"  # ready | working | encoding | done | cancelled | error
        self.frames = self.done = 0
        self.error = ""
        self.playable = False
        self.audio = False  # sonuçta ses var mı
        self.seconds = 0.0
        self._stop = threading.Event()
        self._deleted = False
        self._lock = threading.Lock()
        self._result: Path | None = None
        self._preview: Path | None = None  # tarayıcının oynatabildiği kaynak

    def probe(self) -> dict:
        cap = cv2.VideoCapture(str(self.source))
        try:
            ok, frame = cap.read()
            if not ok:
                raise OSError("Video okunamadı")
            self.frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
        finally:
            cap.release()
        h, w = frame.shape[:2]
        return {"id": self.id, "name": self.name, "width": w, "height": h, "frames": self.frames,
                "duration": self.frames / fps}

    def frame(self, at: float):
        """Videonun `at` (0–1) oranındaki karesi."""
        cap = cv2.VideoCapture(str(self.source))
        try:
            i = min(self.frames - 1, round(at * (self.frames - 1)))
            if i > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:  # kare sayısı bazı dosyalarda tahminîdir: baştan sonuncuya kadar git
                cap.release()
                cap = cv2.VideoCapture(str(self.source))
                for _ in range(i + 1):
                    more, f = cap.read()
                    if not more:
                        break
                    ok, img = True, f
            if not ok:
                raise OSError("Kare okunamadı")
            return img
        finally:
            cap.release()

    def status(self) -> dict:
        return {"state": self.state, "done": self.done, "frames": self.frames, "error": self.error,
                "playable": self.playable, "seconds": round(self.seconds, 1), "audio": self.audio}

    def file(self, which: str) -> Path | None:
        if self.state != "done":
            return None
        return self._result if which == "result" else self._preview

    def start(self, detector, method, strength, keep_audio=False, **opts) -> bool:
        """İşi başlatır; zaten çalışıyorsa False."""
        with self._lock:
            if self.state in ("working", "encoding") or self._deleted:
                return False
            self.state, self.done, self.error = "working", 0, ""
            self._stop.clear()
        threading.Thread(target=self._run, args=(detector, method, strength, keep_audio, opts), daemon=True).start()
        return True

    def _tick(self):
        if self._stop.is_set():
            raise Cancelled
        self.done += 1

    def _run(self, detector, method, strength, keep_audio, opts):
        # Her iş yeni dosyaya yazar: Windows'ta tarayıcının okuduğu eski sonucun üzerine yazılamaz.
        run = uuid.uuid4().hex[:8]
        raw, web = self.dir / f"ham_{run}.mp4", self.dir / f"sonuc_{run}.mp4"
        state = "error"
        try:
            with _job_lock:
                t0 = time.perf_counter()
                stats = anonymize_video(self.source, raw, detector, method, strength, on_frame=self._tick, **opts)
                if not stats["frames"] or not raw.exists():
                    raise OSError("Videoda okunabilir kare yok.")
                self.state = "encoding"
                h264 = reencode_h264(raw, web, self.source if keep_audio else None)
                if h264 and self._preview is None and reencode_h264(self.source, self.dir / "kaynak_web.mp4"):
                    self._preview = self.dir / "kaynak_web.mp4"
                if self._stop.is_set():
                    raise Cancelled
                self.seconds = time.perf_counter() - t0
            self._result = web if h264 else raw
            self.audio = keep_audio and h264 and has_audio(web)
            self.playable = h264 and self._preview is not None
            self.frames = stats["frames"]
            state = "done"
        except Cancelled:
            state = "cancelled"
        except Exception as e:
            self.error = str(e) or type(e).__name__
        finally:
            for f in self.dir.glob("*_*.mp4"):  # yarım ve eski sonuçlar
                if f not in (self._preview, self._result):
                    try:
                        f.unlink()
                    except OSError:
                        pass
            self.state = state
            if self._deleted:
                self._remove()

    def cancel(self):
        self._stop.set()

    def delete(self):
        with self._lock:
            self._deleted = True
            running = self.state in ("working", "encoding")
        self._stop.set()
        if not running:
            self._remove()  # çalışan iş, dosyaları bırakınca kendisi siler

    def _remove(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class VideoStore:
    def __init__(self):
        self._videos: OrderedDict[str, Video] = OrderedDict()
        self._lock = threading.Lock()
        self._dirs: list[Path] = []
        atexit.register(self.clear)
        self._sweep()

    @staticmethod
    def _sweep(max_age=24 * 3600):
        """Zorla kapatılan eski sunucudan kalan klasörleri siler."""
        for d in Path(tempfile.gettempdir()).glob(PREFIX + "*"):
            try:
                if time.time() - d.stat().st_mtime > max_age:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def new(self, name: str) -> Video:
        v = Video(name)
        self._dirs.append(v.dir)
        return v

    def add(self, video: Video) -> dict:
        info = video.probe()
        with self._lock:
            self._videos[video.id] = video
            old = [self._videos.popitem(last=False)[1] for _ in range(len(self._videos) - MAX_VIDEOS)]
        for v in old:
            v.delete()
        return info

    def get(self, video_id: str) -> Video | None:
        with self._lock:
            return self._videos.get(video_id)

    def clear(self):
        with self._lock:
            old = list(self._videos.values())
            self._videos.clear()
        for v in old:
            v.cancel()
        for v in old:  # çalışan iş dosyayı bıraksın diye kısa süre bekle
            for _ in range(30):
                if v.state not in ("working", "encoding"):
                    break
                time.sleep(0.1)
        for d in self._dirs:
            shutil.rmtree(d, ignore_errors=True)
