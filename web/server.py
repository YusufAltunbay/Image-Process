"""Web arayüzünün sunucusu.  Çalıştır:  python -m web   (http://localhost:8000)

Yüz görüntüleri işlendiği için fotoğraflar yalnızca bellekte tutulur (son MAX_IMAGES tanesi), diske yazılmaz.
Videolar geçici klasörde durur; yeni video açılınca ve sunucu kapanınca silinir (web/videos.py).
Anonimleştirme mantığı burada değil, ui/support.py ve ui/protection.py içindedir.
"""
import json
import math
import shutil
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from anonymize.params import FILTERS
from detection import get_detector
from detection.boxes import expand_box
from detection.yolo import screen_model
from ui.protection import assess
from ui.support import BASES, SPECS, decode_image, encode_png, final_boxes, run
from web import live, results
from web.people import People
from web.videos import VideoStore

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 40 * 1024 * 1024
MAX_VIDEO_UPLOAD = 1024 * 1024 * 1024
MAX_IMAGES = 8
KINDS = {"face": "yunet", "plate": "plate", "screen": "screen"}  # tür -> tespitçi
PHOTO = {**KINDS, "face": "yunet-fine"}  # fotoğrafta zaman var: uzaktaki küçük yüzler de aranır
LIVE = {"plate": "plate-fast", "screen": "screen-fast"}  # canlı kamerada bunların hızlısı
VIDEO_SAMPLES = {p.name: p for p in sorted((ROOT / "data").glob("*.mp4"))}
SAMPLES = {p.name: p for p in [*sorted((ROOT / "data").glob("*.jpg")), *sorted((ROOT / "data" / "plates").glob("*.jpg"))]}

app = FastAPI(title="Mahremiyet Koruma", docs_url=None, redoc_url=None)
# Başka bir sitenin DNS hilesiyle (rebinding) yerel sunucudan fotoğraf okumasını engeller.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

_images: OrderedDict = OrderedDict()  # id -> {"img", "name", "boxes"}
_images_lock = threading.Lock()
_detectors: dict = {}
_detect_lock = threading.Lock()  # aynı fotoğraf iki kez aranmasın
# Bir tespitçi aynı anda iki iş parçacığından çağrılamaz; farklı tespitçiler birbirini beklemez.
_detector_locks = {name: threading.Lock() for name in (*KINDS.values(), *LIVE.values(), "yunet-fine")}
_workers = ThreadPoolExecutor(6)  # yüz, plaka ve ekran aynı anda aranır
videos = VideoStore()
people = People()


def _run_detector(name: str, img) -> list:
    with _detector_locks[name]:
        if name not in _detectors:
            _detectors[name] = get_detector(name)
        return _detectors[name].detect(img)


def _detect_kind(kind: str, img) -> list:
    return _run_detector(KINDS[kind], img)


def _detect_live(kinds, img) -> list:
    """Canlı kamera için: plaka ve ekranda hızlı model. Sonuç: [(tür, kutu)].

    Açık kalacak kişilerin yüzleri ayrı türle döner: (("open", kişi no), kutu).
    """
    out = []
    for k in kinds:
        known = people.find("live", img, reset=False) if k == "face" else None
        if known is not None:
            censor, exempt = known
            out += [("face", b) for b in censor] + [(("open", who), b) for b, who in exempt]
        else:
            out += [(k, b) for b in _run_detector(LIVE.get(k, KINDS[k]), img)]
    return out


class KindsDetector:
    """Seçilen türleri arar. Model hatası burada yutulmaz: video sansürsüz çıkmasın, iş hata versin."""

    def __init__(self, kinds, faces=None):
        self.kinds = kinds
        self.faces = faces  # açık kalacak kişiler varsa onları atlayan yüz tespitçisi

    def detect(self, img):
        def one(kind):
            return self.faces.detect(img) if kind == "face" and self.faces else _detect_kind(kind, img)
        return [b for found in _workers.map(one, self.kinds) for b in found]


def _same_site(request: Request) -> bool:
    """İstek bu arayüzden mi geliyor? Başka site sayfaları da localhost'a istek gönderebilir."""
    site, origin = request.headers.get("sec-fetch-site"), request.headers.get("origin")
    if site is not None and site not in ("same-origin", "none"):
        return False
    return origin is None or origin == f"{request.url.scheme}://{request.headers.get('host')}"


@app.middleware("http")
async def only_own_page(request: Request, call_next):
    """Değişiklik yapan istekler (kişi ekleme, kamera açma...) yalnızca kendi sayfamızdan kabul edilir."""
    if request.method not in ("GET", "HEAD") and not _same_site(request):
        return JSONResponse({"detail": "Bu istek arayüzün kendisinden gelmiyor."}, 403)
    return await call_next(request)


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"  # fotoğraflar tarayıcı önbelleğinde kalmasın
    return response


async def _body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Dosya çok büyük (en fazla 40 MB).")
    return bytes(data)


def _decode(data: bytes):
    img = decode_image(data)
    if img is None:
        raise HTTPException(422, "Bu dosya bir görüntü olarak açılamadı. JPG, PNG, WebP veya BMP deneyin.")
    return img


def _add_image(data: bytes, name: str) -> dict:
    return _store_image(_decode(data), name)


def _store_image(img, name: str) -> dict:
    image_id = uuid.uuid4().hex
    with _images_lock:
        _images[image_id] = {"img": img, "name": name, "boxes": None}
        while len(_images) > MAX_IMAGES:
            _images.popitem(last=False)
    h, w = img.shape[:2]
    return {"id": image_id, "name": name, "width": w, "height": h}


def _get_image(image_id: str) -> dict:
    with _images_lock:
        if image_id not in _images:
            raise HTTPException(404, "Fotoğraf artık bellekte değil. Yeniden yükleyin.")
        _images.move_to_end(image_id)
        return _images[image_id]


def _jpeg(img, quality=92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "Görüntü kodlanamadı.")
    return buf.tobytes()


@app.get("/api/config")
def config():
    return {
        "methods": {k: asdict(s) for k, s in SPECS.items()},
        "bases": BASES,
        "filters": FILTERS,
        "samples": list(SAMPLES),
        "video_samples": list(VIDEO_SAMPLES),
        "audio": shutil.which("ffmpeg") is not None,
        "unavailable": {} if screen_model() else
        {"screen": "Ekran modeli yok: python scripts/export_yolo.py"},
    }


@app.post("/api/images")
async def upload(request: Request, name: str = "fotoğraf"):
    return await run_in_threadpool(_add_image, await _body(request), name[:200])


@app.post("/api/samples/{name}")
def sample(name: str):
    if name not in SAMPLES:
        raise HTTPException(404, "Böyle bir örnek yok.")
    return _add_image(SAMPLES[name].read_bytes(), name)


@app.get("/api/images/{image_id}")
def original(image_id: str):
    return Response(_jpeg(_get_image(image_id)["img"]), media_type="image/jpeg")


@app.post("/api/images/{image_id}/detect")
def detect(image_id: str):
    """Kullanılabilir bütün türleri bir kez arar; sonuç görüntüyle birlikte saklanır."""
    entry = _get_image(image_id)
    with _detect_lock:
        if entry["boxes"] is None:
            boxes, errors = [], {}
            jobs = {kind: _workers.submit(_run_detector, PHOTO[kind], entry["img"])
                    for kind in KINDS if kind != "screen" or screen_model()}
            for kind, job in jobs.items():
                try:
                    found = job.result()
                except Exception as e:  # bir model bozuksa diğerleri çalışmaya devam etsin
                    errors[kind] = str(e)
                    continue
                boxes += [{"kind": kind, "x": int(x), "y": int(y), "w": int(w), "h": int(h)} for x, y, w, h in found]
            entry["boxes"] = {"boxes": boxes, "errors": errors}
        return entry["boxes"]


# ---------------------------------------------------------------- açık kalacak kişiler
class PeopleIn(BaseModel):
    threshold: float = Field(ge=0.3, le=0.7)
    same_person: bool


def _add_person(data: bytes, name: str) -> dict:
    try:
        people.add(_decode(data), name)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e)) from e
    return people.info()


@app.get("/api/people")
def list_people():
    return people.info()


@app.post("/api/people")
async def add_person(request: Request, name: str = "fotoğraf"):
    return await run_in_threadpool(_add_person, await _body(request), name[:200])


@app.put("/api/people")
def configure_people(p: PeopleIn):
    people.configure(p.threshold, p.same_person)
    return people.info()


@app.delete("/api/people/{person_id}")
def remove_person(person_id: str):
    people.remove(person_id)
    return people.info()


@app.post("/api/images/{image_id}/match")
def match(image_id: str):
    """Fotoğrafta tanınan kişilerin yüz kutuları (detect'in yüz kutularıyla aynı koordinatlar)."""
    known = people.find("photo", _get_image(image_id)["img"], reset=True)
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h), "person": who}
            for (x, y, w, h), who in (known[1] if known else [])]


class BoxIn(BaseModel):
    kind: Literal["face", "plate", "screen", "manual"]
    x: int
    y: int
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class Settings(BaseModel):
    method: str
    strength: float
    blocks: int | None = Field(None, ge=2, le=32)
    base: str = "gaussian"
    impl: Literal["cv", "manual"] = "cv"
    angle: float = Field(0, ge=0, le=180)
    seed: int | None = Field(None, ge=0, le=10**6)  # None: her seferinde rastgele
    expand: float = Field(0.2, ge=0, le=0.6)
    shape: Literal["rect", "ellipse"] = "rect"
    feather: float = Field(0, ge=0, le=0.5)

    def options(self) -> dict:
        """Yöntemi doğrular, ui/support fonksiyonlarına gidecek seçenekleri döner."""
        if self.method not in SPECS or self.base not in BASES:
            raise HTTPException(422, "Bilinmeyen yöntem.")
        spec = SPECS[self.method]
        if not spec.lo <= self.strength <= spec.hi:
            raise HTTPException(422, f"{spec.strength_label}: {spec.lo}–{spec.hi} arasında olmalı.")
        return dict(shape=self.shape, feather=self.feather, base=self.base, impl=self.impl, angle=self.angle,
                    seed=self.seed, blocks=self.blocks)


class RenderIn(Settings):
    boxes: list[BoxIn] = Field(max_length=2000)
    format: Literal["jpeg", "png"] = "jpeg"


class VideoIn(Settings):
    kinds: list[Literal["face", "plate", "screen"]] = Field(min_length=1, max_length=3)
    detect_every: int = Field(5, ge=1, le=30)
    keep_audio: bool = False  # ses de kişiyi tanıtabilir: yalnızca istenince eklenir


@app.post("/api/images/{image_id}/render")
def render(image_id: str, r: RenderIn):
    """Sansürlü görüntü (gövde) + ölçümler (X-Result başlığı, JSON)."""
    img = _get_image(image_id)["img"]
    opts = r.options()
    H, W = img.shape[:2]
    raw = [(b.x, b.y, b.w, b.h) for b in r.boxes]
    res = run(img, final_boxes(raw, (H, W), r.expand), r.method, r.strength, **opts)
    faces = [expand_box(b, r.expand, W, H) for b, src in zip(raw, r.boxes) if src.kind == "face"]
    result = {
        "ms": round(res["ms"], 1),
        "leak_px": int(res["leak_px"]),
        **{k: None if math.isnan(res[k]) else round(float(res[k]), 2) for k in ("psnr_in", "ssim_in")},
        "protection": assess([b for b in faces if b], r.method, r.strength, **opts),
    }
    body, mime = (encode_png(res["out"]), "image/png") if r.format == "png" else (_jpeg(res["out"]), "image/jpeg")
    return Response(body, media_type=mime, headers={"X-Result": json.dumps(result)})


# ---------------------------------------------------------------- video
def _video(video_id: str):
    v = videos.get(video_id)
    if v is None:
        raise HTTPException(404, "Video artık açık değil. Yeniden yükleyin.")
    return v


def _open_video(video) -> dict:
    try:
        return {**videos.add(video), "frame": _frame(video, 0.0)}
    except OSError as e:
        video.delete()
        raise HTTPException(422, "Bu dosya bir video olarak açılamadı. MP4, MOV, AVI veya MKV deneyin.") from e


def _frame(video, at: float) -> dict:
    return _store_image(video.frame(at), video.name)


@app.post("/api/videos")
async def upload_video(request: Request, name: str = "video.mp4"):
    video = videos.new(name[:200])
    try:
        with open(video.source, "wb") as f:
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_VIDEO_UPLOAD:
                    raise HTTPException(413, "Video çok büyük (en fazla 1 GB).")
                await run_in_threadpool(f.write, chunk)
    except BaseException:  # yarıda kesilen yükleme de diskte kalmasın
        video.delete()
        raise
    return await run_in_threadpool(_open_video, video)


@app.post("/api/video-samples/{name}")
def video_sample(name: str):
    if name not in VIDEO_SAMPLES:
        raise HTTPException(404, "Böyle bir örnek yok.")
    video = videos.new(name)
    shutil.copyfile(VIDEO_SAMPLES[name], video.source)
    return _open_video(video)


@app.post("/api/videos/{video_id}/frame")
def video_frame(video_id: str, at: float = Query(0, ge=0, le=1)):
    """Videonun `at` oranındaki karesini önizleme fotoğrafı olarak açar."""
    try:
        return _frame(_video(video_id), at)
    except OSError as e:
        raise HTTPException(422, "Bu kare okunamadı.") from e


@app.post("/api/videos/{video_id}/process")
def process_video(video_id: str, r: VideoIn):
    video, opts = _video(video_id), r.options()
    if "screen" in r.kinds and not screen_model():
        raise HTTPException(422, "Ekran modeli yok: python scripts/export_yolo.py")
    slow = [k for k in r.kinds if k != "face"]
    if not video.start(KindsDetector([k for k in r.kinds if k == "face"], people.build()), r.method, r.strength,
                       slow_detector=KindsDetector(slow) if slow else None, detect_every=r.detect_every,
                       expand=r.expand, keep_audio=r.keep_audio, **opts):
        raise HTTPException(409, "Bu video zaten işleniyor.")
    return video.status()


@app.get("/api/videos/{video_id}")
def video_status(video_id: str):
    return _video(video_id).status()


@app.post("/api/videos/{video_id}/cancel")
def cancel_video(video_id: str):
    video = _video(video_id)
    video.cancel()
    return video.status()


@app.get("/api/videos/{video_id}/{which}")
def video_file(video_id: str, which: Literal["source", "result"], download: bool = False):
    video = _video(video_id)
    path = video.file(which)
    if path is None:
        raise HTTPException(404, "Video henüz hazır değil.")
    return FileResponse(path, media_type="video/mp4",
                        filename=f"sansurlu_{Path(video.name).stem}.mp4" if download else None)


# ---------------------------------------------------------------- canlı kamera
class LiveIn(Settings):
    kinds: list[Literal["face", "plate", "screen"]] = Field(max_length=3)
    source: int = Field(0, ge=0, le=9)
    mirror: bool = True


_live: live.LiveSession | None = None
_live_lock = threading.Lock()


@app.post("/api/live")
def start_live(r: LiveIn):
    """Kamerayı açar; aynı kamera zaten açıksa yalnızca ayarları değiştirir."""
    global _live
    settings = {"kinds": [k for k in r.kinds if k != "screen" or screen_model()], "method": r.method,
                "strength": r.strength, "options": r.options(), "expand": r.expand}
    with _live_lock:
        if _live and _live.running and (_live.source, _live.mirror) == (r.source, r.mirror):
            _live.update(settings)
        else:
            if _live:
                _live.stop()
            _live = live.LiveSession(_detect_live, r.source, r.mirror, settings)
        return {"id": _live.id}


@app.get("/api/live/{session_id}/frame")
def live_frame(session_id: str, after: int = 0, raw: bool = False):
    session = _live
    if session is None or session.id != session_id:
        raise HTTPException(410, "Kamera başka bir sekmede açıldı ya da kapatıldı.")
    frame = session.wait_frame(after)
    if frame is None:
        if not session.running:
            raise HTTPException(410, session.error or "Kamera kapatıldı.")
        return Response(status_code=204)  # kamera hâlâ açılıyor
    body, headers = live.encode(frame, raw)
    return Response(body, media_type="application/octet-stream", headers=headers)


@app.delete("/api/live/{session_id}")
def stop_live(session_id: str):
    with _live_lock:
        if _live and _live.id == session_id:
            _live.stop()
    return {}


@app.get("/api/results")
def get_results():
    try:
        return results.load()
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise HTTPException(500, f"results/ klasöründeki deney dosyaları okunamadı: {e}") from e


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
