"""Web arayüzünün sunucusu.  Çalıştır:  python -m web   (http://localhost:8000)

Yüz görüntüleri işlendiği için fotoğraflar yalnızca bellekte tutulur (son MAX_IMAGES tanesi), diske yazılmaz.
Anonimleştirme mantığı burada değil, ui/support.py ve ui/protection.py içindedir.
"""
import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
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

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 40 * 1024 * 1024
MAX_IMAGES = 8
KINDS = {"face": "yunet", "plate": "plate", "screen": "screen"}  # tür -> tespitçi
SAMPLES = {p.name: p for p in [*sorted((ROOT / "data").glob("*.jpg")), *sorted((ROOT / "data" / "plates").glob("*.jpg"))]}

app = FastAPI(title="Mahremiyet Koruma", docs_url=None, redoc_url=None)
# Başka bir sitenin DNS hilesiyle (rebinding) yerel sunucudan fotoğraf okumasını engeller.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

_images: OrderedDict = OrderedDict()  # id -> {"img", "name", "boxes"}
_images_lock = threading.Lock()
_detectors: dict = {}
_detect_lock = threading.Lock()  # OpenCV tespitçileri aynı anda iki iş parçacığından çağrılamaz


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"  # fotoğraflar tarayıcı önbelleğinde kalmasın
    return response


def _add_image(data: bytes, name: str) -> dict:
    img = decode_image(data)
    if img is None:
        raise HTTPException(422, "Bu dosya bir görüntü olarak açılamadı. JPG, PNG, WebP veya BMP deneyin.")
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
            for kind, det_name in KINDS.items():
                if kind == "screen" and not SCREEN_MODEL.exists():
                    continue
                try:
                    if kind not in _detectors:
                        _detectors[kind] = get_detector(det_name)
                    found = _detectors[kind].detect(entry["img"])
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


class RenderIn(BaseModel):
    boxes: list[BoxIn] = Field(max_length=2000)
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
    format: Literal["jpeg", "png"] = "jpeg"


@app.post("/api/images/{image_id}/render")
def render(image_id: str, r: RenderIn):
    """Sansürlü görüntü (gövde) + ölçümler (X-Result başlığı, JSON)."""
    img = _get_image(image_id)["img"]
    if r.method not in SPECS or r.base not in BASES:
        raise HTTPException(422, "Bilinmeyen yöntem.")
    spec = SPECS[r.method]
    if not spec.lo <= r.strength <= spec.hi:
        raise HTTPException(422, f"{spec.strength_label}: {spec.lo}–{spec.hi} arasında olmalı.")
    H, W = img.shape[:2]
    raw = [(b.x, b.y, b.w, b.h) for b in r.boxes]
    opts = dict(shape=r.shape, feather=r.feather, base=r.base, impl=r.impl, angle=r.angle, seed=r.seed, blocks=r.blocks)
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


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
