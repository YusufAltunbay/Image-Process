"""Web sunucusu ve koruma tahmini."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ui.protection import THRESHOLDS, assess
from ui.support import SPECS
from web import server

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(server.app, base_url="http://localhost")


def _upload(img=None):
    data = (ROOT / "data" / "lena.jpg").read_bytes() if img is None else cv2.imencode(".png", img)[1].tobytes()
    r = client.post("/api/images?name=a.png", content=data)
    assert r.status_code == 200
    return r.json()


def _render(image_id, boxes, **kw):
    return client.post(f"/api/images/{image_id}/render",
                       json={"boxes": boxes, "method": "mosaic", "strength": 16, **kw})


BOX = {"kind": "face", "x": 200, "y": 190, "w": 150, "h": 150}


# ---- koruma tahmini
def test_thresholds_come_from_experiment():
    assert THRESHOLDS["mosaic"] == 12 and THRESHOLDS["gaussian"] is None and THRESHOLDS["motion"] is None


def test_protection_scales_with_face_size():
    small, big = (0, 0, 146, 146), (0, 0, 600, 600)
    assert assess([small], "mosaic", 12)["level"] == "ok"
    assert assess([small], "mosaic", 11)["level"] == "weak"
    r = assess([small, big], "mosaic", 16)
    assert r["level"] == "weak" and r["weak"] == 1          # 16 px büyük yüzde yetmez
    assert assess([small, big], "mosaic", 16, blocks=8)["level"] == "ok"
    assert assess([small, big], "mosaic", 16, blocks=24)["weak"] == 2


def test_protection_never_none_adaptive_and_unmeasured():
    f = [(0, 0, 146, 146)]
    assert assess(f, "gaussian", 101)["level"] == "never"
    assert assess(f, "adaptive", 0.3, base="gaussian")["level"] == "never"
    assert assess(f, "adaptive", 0.3, base="mean")["level"] == "ok"
    assert assess(f, "adaptive", 0.05, base="mean")["level"] == "weak"
    assert assess([], "mosaic", 2)["level"] == "none"
    assert assess(f, "mosaic", 16)["measured"] and not assess(f, "mosaic", 16, shape="ellipse")["measured"]


# ---- sunucu
def test_config_lists_methods_and_page_is_served():
    c = client.get("/api/config").json()
    assert set(c["methods"]) == set(SPECS) and "lena.jpg" in c["samples"]
    page = client.get("/")
    assert page.status_code == 200 and "https://" not in page.text      # dış kaynak yok
    assert client.get("/static/app.js").status_code == 200


def test_upload_detect_render_face():
    im = _upload()
    assert (im["width"], im["height"]) == (512, 512)
    boxes = client.post(f"/api/images/{im['id']}/detect").json()["boxes"]
    assert [b["kind"] for b in boxes].count("face") == 1 and not any(b["kind"] == "plate" for b in boxes)
    r = _render(im["id"], boxes, format="png")
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    orig = cv2.imread(str(ROOT / "data" / "lena.jpg"))
    b = next(b for b in boxes if b["kind"] == "face")
    s = np.s_[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]]
    assert out.shape == orig.shape and (out[s] != orig[s]).any()
    assert json.loads(r.headers["X-Result"])["leak_px"] == 0


def test_detect_labels_plate():
    im = client.post("/api/samples/Skoda_Kodiaq_in_Pendik.jpg").json()
    assert "plate" in [b["kind"] for b in client.post(f"/api/images/{im['id']}/detect").json()["boxes"]]


def test_render_without_boxes_returns_original_and_null_metrics():
    img = np.random.default_rng(0).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    r = _render(_upload(img)["id"], [], format="png")
    assert (cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) == img).all()
    res = json.loads(r.headers["X-Result"])
    assert res["psnr_in"] is None and res["protection"]["level"] == "none"


@pytest.mark.parametrize("method", list(SPECS))
def test_every_method_renders(method):
    r = _render(_upload()["id"], [BOX], method=method, strength=SPECS[method].default, shape="ellipse", feather=0.2)
    assert r.status_code == 200 and json.loads(r.headers["X-Result"])["leak_px"] == 0


@pytest.mark.parametrize("bad", [{"method": "yok"}, {"strength": 1000}, {"base": "adaptive"}, {"expand": 5},
                                 {"boxes": [{**BOX, "w": 0}]}])
def test_bad_parameters_rejected(bad):
    assert _render(_upload()["id"], bad.pop("boxes", [BOX]), **bad).status_code == 422


def test_bad_uploads_and_unknown_ids():
    assert client.post("/api/images", content=b"bu resim degil").status_code == 422
    assert client.post("/api/images", content=b"").status_code == 422
    assert client.get("/api/images/yok").status_code == 404
    assert client.post("/api/samples/..%2Fapp.py").status_code == 404


def test_upload_size_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD", 10)
    assert client.post("/api/images", content=b"x" * 11).status_code == 413


def test_old_images_leave_memory():
    first = _upload()["id"]
    for _ in range(server.MAX_IMAGES):
        _upload(np.zeros((10, 10, 3), np.uint8))
    assert client.get(f"/api/images/{first}").status_code == 404


def test_only_local_host_header_accepted():
    assert client.get("/api/config", headers={"host": "kotu.example"}).status_code == 400
