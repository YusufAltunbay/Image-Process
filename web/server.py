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
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from anonymize.params import FILTERS
from detection import get_detector
from detection.boxes import expand_box
from detection.yolo import DEFAULT_MODEL as SCREEN_MODEL
from ui.protection import assess
from ui.support import BASES, SPECS, decode_image, encode_png, final_boxes, run
from web import live
from web.videos import VideoStore

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 40 * 1024 * 1024
MAX_VIDEO_UPLOAD = 1024 * 1024 * 1024
MAX_IMAGES = 8
KINDS = {"face": "yunet", "plate": "plate", "screen": "screen"}  # tür -> tespitçi
VIDEO_SAMPLES = {p.name: p for p in sorted((ROOT / "data").glob("*.mp4"))}
SAMPLES = {p.name: p for p in [*sorted((ROOT / "data").glob("*.jpg")), *sorted((ROOT / "data" / "plates").glob("*.jpg"))]}

app = FastAPI(title="Mahremiyet Koruma", docs_url=None, redoc_url=None)
# Başka bir sitenin DNS hilesiyle (rebinding) yerel sunucudan fotoğraf okumasını engeller.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

_images: OrderedDict = OrderedDict()  # id -> {"img", "name", "boxes"}
_images_lock = threading.Lock()
_detectors: dict = {}
_detect_lock = threading.Lock()  # OpenCV tespitçileri aynı anda iki iş parçacığından çağrılamaz
videos = VideoStore()


def _detect_kind(kind: str, img) -> list:
    """_detect_lock tutulurken çağrılır."""
    if kind not in _detectors:
        _detectors[kind] = get_detector(KINDS[kind])
    return _detectors[kind].detect(img)


def _detect_live(kinds, img) -> list:
    """Canlı kamera için: plakada tek geçişli hızlı model. Sonuç: [(tür, kutu)]."""
    with _detect_lock:
        if "plate" in kinds and "plate-fast" not in _detectors:
            _detectors["plate-fast"] = get_detector("plate-fast")
        return [(k, b) for k in kinds
                for b in (_detectors["plate-fast"].detect(img) if k == "plate" else _detect_kind(k, img))]


class KindsDetector:
    """Seçilen türleri arar. Model hatası burada yutulmaz: video sansürsüz çıkmasın, iş hata versin."""

    def __init__(self, kinds):
        self.kinds = kinds

    def detect(self, img):
        with _detect_lock:
            return [b for k in self.kinds for b in _detect_kind(k, img)]


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"  # fotoğraflar tarayıcı önbelleğinde kalmasın
    return response


def _add_image(data: bytes, name: str) -> dict:
    img = decode_image(data)
    if img is None:
        raise HTTPException(422, "Bu dosya bir görüntü olarak açılamadı. JPG, PNG, WebP veya BMP deneyin.")
    return _store_image(img, name)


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
        "unavailable": {} if SCREEN_MODEL.exists() else
        {"screen": "Ekran modeli yok: python scripts/export_yolo.py"},
    }


@app.post("/api/images")
async def upload(request: Request, name: str = "fotoğraf"):
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Dosya çok büyük (en fazla 40 MB).")
    return await run_in_threadpool(_add_image, bytes(data), name[:200])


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
            for kind in KINDS:
                if kind == "screen" and not SCREEN_MODEL.exists():
                    continue
                try:
                    found = _detect_kind(kind, entry["img"])
                except Exception as e:  # bir model bozuksa diğerleri çalışmaya devam etsin
                    errors[kind] = str(e)
                    continue
                boxes += [{"kind": kind, "x": int(x), "y": int(y), "w": int(w), "h": int(h)} for x, y, w, h in found]
            entry["boxes"] = {"boxes": boxes, "errors": errors}
        return entry["boxes"]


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
    seed: int = Field(0, ge=0, le=10**6)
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
    if "screen" in r.kinds and not SCREEN_MODEL.exists():
        raise HTTPException(422, "Ekran modeli yok: python scripts/export_yolo.py")
    if not video.start(KindsDetector(r.kinds), r.method, r.strength, detect_every=r.detect_every,
                       expand=r.expand, **opts):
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
    detect_every: int = Field(3, ge=1, le=30)
    source: int = Field(0, ge=0, le=9)
    mirror: bool = True


_live: live.LiveSession | None = None
_live_lock = threading.Lock()


@app.post("/api/live")
def start_live(r: LiveIn):
    """Kamerayı açar; aynı kamera zaten açıksa yalnızca ayarları değiştirir."""
    global _live
    settings = {"kinds": [k for k in r.kinds if k != "screen" or SCREEN_MODEL.exists()], "method": r.method,
                "strength": r.strength, "options": r.options(), "expand": r.expand, "detect_every": r.detect_every}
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


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
