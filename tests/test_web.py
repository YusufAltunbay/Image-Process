"""Web sunucusu ve koruma tahmini."""
import json
import time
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
    assert THRESHOLDS["mean"] == 41 and THRESHOLDS["median"] == 51      # yöntemi bilen saldırgan eşiği yükseltir


def test_strictest_threshold_wins():
    from ui.protection import strictest
    assert strictest({"a": 5, "b": 9, "c": None, "d": 3}, {"a": 8, "b": 2, "c": 4, "d": None}) == {"a": 8, "b": 9, "c": None, "d": None}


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


# ---- video
VIDEO = ROOT / "data" / "test_pan.mp4"
SETTINGS = {"method": "mosaic", "strength": 16, "blocks": 8, "kinds": ["face"]}


def _open_video():
    r = client.post("/api/videos?name=deneme.mp4", content=VIDEO.read_bytes())
    assert r.status_code == 200, r.text
    return r.json()


def _wait(video_id, until=("done", "error", "cancelled"), timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get(f"/api/videos/{video_id}").json()
        if s["state"] in until:
            return s
        time.sleep(0.05)
    raise AssertionError(s)


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def test_video_preview_frame_uses_photo_endpoints():
    v = _open_video()
    assert v["frames"] == 60 and (v["frame"]["width"], v["frame"]["height"]) == (512, 512)
    later = client.post(f"/api/videos/{v['id']}/frame?at=1").json()
    assert later["id"] != v["frame"]["id"] and client.get(f"/api/images/{later['id']}").status_code == 200
    assert any(b["kind"] == "face" for b in client.post(f"/api/images/{later['id']}/detect").json()["boxes"])
    assert client.post(f"/api/videos/{v['id']}/frame?at=2").status_code == 422


def test_video_process_and_download(tmp_path):
    v = _open_video()
    assert client.get(f"/api/videos/{v['id']}/result").status_code == 404
    assert client.post(f"/api/videos/{v['id']}/process", json=SETTINGS).status_code == 200
    s = _wait(v["id"])
    assert s["state"] == "done" and s["done"] == s["frames"] == 60, s
    r = client.get(f"/api/videos/{v['id']}/result?download=true")
    assert "sansurlu_deneme.mp4" in r.headers["content-disposition"]
    (tmp_path / "o.mp4").write_bytes(r.content)
    out, src = _frames(tmp_path / "o.mp4"), _frames(VIDEO)
    assert len(out) == 60 and out[0].shape == src[0].shape
    # yüz bölgesi her karede, arka plandan çok daha fazla değişmiş olmalı
    det = server.KindsDetector(["face"])
    for i in (0, 7, 33, 59):
        x, y, w, h = max(det.detect(src[i]), key=lambda b: b[2] * b[3])
        diff = cv2.absdiff(out[i], src[i]).mean(axis=2)
        assert diff[y:y + h, x:x + w].mean() > 3 * diff[:60, :60].mean() + 3
    if s["playable"]:
        assert client.get(f"/api/videos/{v['id']}/source", headers={"range": "bytes=0-99"}).status_code == 206


def test_video_cancel_then_restart():
    v = _open_video()
    url = f"/api/videos/{v['id']}"
    client.post(url + "/process", json={**SETTINGS, "kinds": ["face", "plate"], "detect_every": 1})
    assert client.post(url + "/process", json=SETTINGS).status_code == 409      # aynı anda iki iş yok
    client.post(url + "/cancel")
    assert _wait(v["id"])["state"] == "cancelled" and client.get(url + "/result").status_code == 404
    client.post(url + "/process", json=SETTINGS)
    assert _wait(v["id"])["state"] == "done"


def test_video_detector_failure_is_an_error_not_an_uncensored_video(monkeypatch):
    v = _open_video()

    def broken(kind, img):
        raise RuntimeError("model bozuk")
    monkeypatch.setattr(server, "_detect_kind", broken)
    client.post(f"/api/videos/{v['id']}/process", json=SETTINGS)
    s = _wait(v["id"])
    assert s["state"] == "error" and "model bozuk" in s["error"]
    assert client.get(f"/api/videos/{v['id']}/result").status_code == 404


def test_bad_video_and_old_files_are_deleted():
    before = set(server.videos._dirs)
    assert client.post("/api/videos?name=x.mp4", content=b"video degil").status_code == 422
    assert not any(d.exists() for d in set(server.videos._dirs) - before)
    first = server.videos.get(_open_video()["id"])
    _open_video(), _open_video()
    assert server.videos.get(first.id) is None and not first.dir.exists()


def test_video_bad_settings():
    url = f"/api/videos/{_open_video()['id']}/process"
    for bad in ({"kinds": []}, {"kinds": ["manual"]}, {"strength": 999}, {"detect_every": 0}):
        assert client.post(url, json={**SETTINGS, **bad}).status_code == 422
    assert client.get("/api/videos/yok").status_code == 404


def test_reencode_odd_size(tmp_path):
    import shutil
    from ui.support import reencode_h264
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg yok")
    w = cv2.VideoWriter(str(tmp_path / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (101, 75))
    for _ in range(5):
        w.write(np.full((75, 101, 3), 90, np.uint8))
    w.release()
    assert reencode_h264(tmp_path / "a.mp4", tmp_path / "b.mp4")


# ---- canlı kamera (gerçek kamera yerine lena görüntüsü)
@pytest.fixture
def fake_camera(monkeypatch):
    from ui import support
    state = {"open": 0, "closed": 0}

    def frames(source=0, mirror=False, **_):
        if source == 9:
            raise OSError("yok")
        img = cv2.imread(str(ROOT / "data" / "lena.jpg"))
        state["open"] += 1
        try:
            while True:
                time.sleep(0.01)
                yield img.copy()
        finally:
            state["closed"] += 1
    monkeypatch.setattr(support, "camera_frames", frames)
    yield state
    if server._live:
        server._live.stop()


LIVE = {"method": "mosaic", "strength": 16, "blocks": 8, "kinds": ["face"]}


def _live_frame(sid, after=0, raw=False):
    for _ in range(10):
        r = client.get(f"/api/live/{sid}/frame?after={after}&raw={str(raw).lower()}")
        if r.status_code != 204:
            return r
    raise AssertionError("kare gelmedi")


def _jpg(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def test_live_frames_are_censored_and_raw_only_on_request(fake_camera):
    sid = client.post("/api/live", json=LIVE).json()["id"]
    r = _live_frame(sid)
    info = json.loads(r.headers["X-Result"])
    assert info["split"] == len(r.content)                    # istenmedikçe özgün kare gönderilmez
    assert info["counts"] == {"face": 1} and info["protection"]["level"] == "ok"
    r2 = _live_frame(sid, info["n"], raw=True)
    i2 = json.loads(r2.headers["X-Result"])
    out, orig = _jpg(r2.content[:i2["split"]]), _jpg(r2.content[i2["split"]:])
    assert i2["n"] > info["n"] and out.shape == orig.shape == (512, 512, 3)
    assert cv2.absdiff(out, orig)[270:350, 240:330].mean() > 10 and cv2.absdiff(out, orig)[:60, :60].mean() < 3


def test_live_settings_change_without_reopening_camera(fake_camera):
    sid = client.post("/api/live", json=LIVE).json()["id"]
    n = json.loads(_live_frame(sid).headers["X-Result"])["n"]
    assert client.post("/api/live", json={**LIVE, "blocks": None, "method": "gaussian", "strength": 31}).json()["id"] == sid
    info = json.loads(_live_frame(sid, n + 3).headers["X-Result"])
    assert info["protection"]["level"] == "never" and fake_camera["open"] == 1


def test_live_stop_and_idle_release_camera(fake_camera, monkeypatch):
    from web import live
    sid = client.post("/api/live", json=LIVE).json()["id"]
    _live_frame(sid)
    client.delete(f"/api/live/{sid}")
    assert fake_camera["closed"] == 1 and _live_frame(sid).status_code == 410
    monkeypatch.setattr(live, "IDLE_SECONDS", 0.3)            # sekme kapandı: kimse kare istemiyor
    sid2 = client.post("/api/live", json=LIVE).json()["id"]
    end = time.time() + 5
    while fake_camera["closed"] < 2 and time.time() < end:
        time.sleep(0.05)
    assert fake_camera["closed"] == 2 and _live_frame(sid2).status_code == 410


def test_live_camera_missing_and_broken_model(fake_camera, monkeypatch):
    r = _live_frame(client.post("/api/live", json={**LIVE, "source": 9}).json()["id"])
    assert r.status_code == 410 and "açılamadı" in r.json()["detail"]

    def broken(kinds, img):
        raise RuntimeError("model bozuk")
    monkeypatch.setattr(server, "_detect_live", broken)
    r = _live_frame(client.post("/api/live", json=LIVE).json()["id"])
    assert r.status_code == 410 and "model bozuk" in r.json()["detail"]
    server._live.stop()
    assert fake_camera["closed"] == fake_camera["open"] == 1
    assert client.post("/api/live", json={**LIVE, "source": 99}).status_code == 422


def test_live_slow_models_do_not_block_frames_but_first_frame_waits(fake_camera, monkeypatch):
    real, calls = server._detect_live, []

    def detect(kinds, img):
        if "plate" in kinds:
            time.sleep(0.4)
            calls.append(time.time())
            return [("plate", (20, 20, 80, 40))]
        return real(kinds, img)
    monkeypatch.setattr(server, "_detect_live", detect)
    sid = client.post("/api/live", json={**LIVE, "kinds": ["face", "plate"]}).json()["id"]
    info = json.loads(_live_frame(sid).headers["X-Result"])
    assert calls and info["counts"]["plate"] == 1             # plaka aranmadan hiçbir kare gösterilmez
    t0, seen = time.time(), 0
    while time.time() - t0 < 1.5:
        info = json.loads(_live_frame(sid, info["n"]).headers["X-Result"])
        assert info["counts"] == {"face": 1, "plate": 1}
        seen += 1
    assert seen > 2 * sum(c > t0 for c in calls)              # kareler yavaş modeli beklemiyor


def test_live_face_stays_covered_when_detector_blinks():
    from web.live import HOLD_FRAMES, LiveSession
    img = cv2.imread(str(ROOT / "data" / "lena.jpg"))
    box, results = (200, 190, 150, 170), []
    s = LiveSession.__new__(LiveSession)
    s._detect = lambda kinds, f: results.pop(0)
    results[:] = [[("face", box)]] + [[]] * (HOLD_FRAMES + 1)
    tracks, _ = s._faces([], img, None)
    moved = np.roll(img, 12, axis=1)
    tracks, _ = s._faces(tracks, moved, img)
    assert abs(tracks[0].box[0] - 212) <= 2                   # kaçan yüz takip edilir
    for _ in range(HOLD_FRAMES - 1):
        tracks, _ = s._faces(tracks, moved, moved)
        assert len(tracks) == 1
    assert s._faces(tracks, moved, moved)[0] == []               # sonsuza dek kalmaz


# ---- açık kalacak kişiler
@pytest.fixture
def no_people():
    yield
    for p in client.get("/api/people").json()["people"]:
        client.delete(f"/api/people/{p['id']}")
    client.put("/api/people", json={"threshold": 0.4, "same_person": False})


def _add_person(img):
    return client.post("/api/people?name=ben.png", content=cv2.imencode(".png", img)[1].tobytes())


def _lena_and_messi():
    lena, messi = (cv2.imread(str(ROOT / "data" / f)) for f in ("lena.jpg", "messi5.jpg"))
    return lena, np.hstack([lena, cv2.resize(messi, None, fx=512 / messi.shape[0], fy=512 / messi.shape[0])])


def test_people_photo_match_opens_only_that_face(no_people):
    lena, group = _lena_and_messi()
    im = _upload(group)
    faces = [b for b in client.post(f"/api/images/{im['id']}/detect").json()["boxes"] if b["kind"] == "face"]
    assert len(faces) >= 2 and client.post(f"/api/images/{im['id']}/match").json() == []   # kişi yokken herkes kapalı
    p = _add_person(lena[:, ::-1]).json()["people"]
    assert len(p) == 1 and p[0]["faces"] == 1 and p[0]["thumb"].startswith("data:image/jpeg") and "ref" not in p[0]
    m = client.post(f"/api/images/{im['id']}/match").json()
    assert len(m) == 1 and m[0]["person"] == 0 and m[0]["x"] < 512
    assert {k: m[0][k] for k in "xywh"} in [{k: f[k] for k in "xywh"} for f in faces]      # kutular detect ile birebir aynı
    client.delete(f"/api/people/{p[0]['id']}")
    assert client.post(f"/api/images/{im['id']}/match").json() == []


def test_people_bad_reference_and_settings(no_people):
    r = _add_person(np.full((200, 200, 3), 120, np.uint8))
    assert r.status_code == 422 and "yüz bulunamadı" in r.json()["detail"]
    assert client.post("/api/people", content=b"degil").status_code == 422
    assert client.get("/api/people").json()["people"] == []
    assert client.put("/api/people", json={"threshold": 0.1, "same_person": False}).status_code == 422
    lena, group = _lena_and_messi()
    _add_person(group)
    _add_person(lena)
    im = _upload(lena[:, ::-1])
    client.put("/api/people", json={"threshold": 0.7, "same_person": True})
    assert server.people.build().matcher.owner == [0, 0] and server.people.build().threshold == 0.7
    assert len(client.post(f"/api/images/{im['id']}/match").json()) <= 1


def test_people_video_leaves_person_open(no_people, tmp_path):
    lena, group = _lena_and_messi()
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (group.shape[1], group.shape[0]))
    for _ in range(6):
        w.write(group)
    w.release()
    _add_person(lena)
    im = _upload(group)
    faces = [b for b in client.post(f"/api/images/{im['id']}/detect").json()["boxes"] if b["kind"] == "face"]
    other = max((b for b in faces if b["x"] > 512), key=lambda b: b["w"])
    v = client.post("/api/videos?name=v.mp4", content=path.read_bytes()).json()
    client.post(f"/api/videos/{v['id']}/process", json={"kinds": ["face"], "method": "median", "strength": 41, "detect_every": 2})
    assert _wait(v["id"])["state"] == "done"
    out = tmp_path / "o.mp4"
    out.write_bytes(client.get(f"/api/videos/{v['id']}/result").content)
    diff = cv2.absdiff(_frames(out)[-1], group)
    x, y, bw, bh = (other[k] for k in "xywh")
    assert diff[y:y + bh, x:x + bw].mean() > 2 * diff[270:350, 240:330].mean()


def test_people_live_added_and_removed_while_running(no_people, fake_camera):
    sid = client.post("/api/live", json=LIVE).json()["id"]
    info = json.loads(_live_frame(sid).headers["X-Result"])
    assert info["counts"]["face"] == 1 and info["people"] == []

    def until(ok):
        n = info["n"]
        for _ in range(200):
            i = json.loads(_live_frame(sid, n).headers["X-Result"])
            n = i["n"]
            if ok(i):
                return i
        raise AssertionError(i)
    p = _add_person(cv2.imread(str(ROOT / "data" / "lena.jpg"))).json()["people"][0]
    i = until(lambda i: i["people"])
    assert i["people"] == [0] and i["counts"]["face"] == 0    # eski sansür tanınan yüzün üstünde kalmaz
    r = _live_frame(sid, i["n"], raw=True)
    split = json.loads(r.headers["X-Result"])["split"]
    assert cv2.absdiff(_jpg(r.content[:split]), _jpg(r.content[split:])).max() == 0
    client.delete(f"/api/people/{p['id']}")
    assert until(lambda i: not i["people"])["counts"]["face"] == 1 and fake_camera["open"] == 1


def test_live_faces_reuse_identity_only_while_faces_stay_put(no_people, monkeypatch):
    from web.people import REUSE_FRAMES, LiveFaces
    lena, group = _lena_and_messi()
    _add_person(lena)
    detector = server.people.build()
    calls, analyze = [], detector.analyze
    monkeypatch.setattr(detector, "analyze", lambda img, reset=False: calls.append(1) or analyze(img, reset))
    live = LiveFaces(detector)
    first = live.analyze(lena)
    assert first["exempt_people"] == [0] and not first["censor"]
    for _ in range(REUSE_FRAMES):
        assert live.analyze(np.roll(lena, 3, axis=1))["exempt_people"] == [0]
    assert len(calls) == 1
    live.analyze(lena)
    assert len(calls) == 2                                    # belirli aralıkla yeniden tanır
    r = live.analyze(group)                                   # yeni yüz geldi: beklemeden tanır ve kapatır
    assert len(calls) == 3 and r["exempt_people"] == [0] and r["censor"]
    live.analyze(np.roll(group, 200, axis=1))
    assert len(calls) == 4                                    # yüzler yerinden oynadı


# ---- sonuçlar ekranı
def test_results_match_experiment_files():
    r = client.get("/api/results").json()
    m = r["reid"]["methods"]
    assert set(m) == set(THRESHOLDS) and {k: v["safe"] for k, v in m.items()} == THRESHOLDS
    for v in m.values():                                      # "güvenli" = bu ayar ve sonrası %10'un altında
        assert all((max(p["rank1"], p["informed"]) <= 0.1 * r["reid"]["baseline"]) for p in v["points"] if v["safe"] and p["strength"] >= v["safe"])
    assert len({p["face"] for v in m.values() for p in v["points"]}) == sum(len(v["points"]) for v in m.values())
    assert any(abs(s["threshold"] - r["faces"]["used"]) < 1e-3 for s in r["faces"]["sweep"])
    assert [p["total"] for p in r["plates"]] == [7, 7, 7] and all(p["ms"] > 0 for p in r["plates"])
    assert any(p["threshold"] == r["people"]["used"] for p in r["people"]["rows"])


# ---- karıştırma tohumu
def test_shuffle_seed_is_random_unless_given():
    from anonymize.params import call_args
    seeds = {call_args("shuffle", 24)[1]["seed"] for _ in range(5)}
    assert len(seeds) == 5 and min(seeds) > 10**6 and call_args("shuffle", 24, seed=0)[1]["seed"] == 0
    im = _upload()
    kw = dict(method="shuffle", strength=32, format="png")
    a, b = _render(im["id"], [BOX], **kw), _render(im["id"], [BOX], **kw)
    assert a.content != b.content
    assert json.loads(a.headers["X-Result"])["protection"]["level"] == "ok"
    c, d = _render(im["id"], [BOX], seed=0, **kw), _render(im["id"], [BOX], seed=0, **kw)
    assert c.content == d.content                             # istenirse tekrarlanabilir, ama uyarı verir
    assert json.loads(c.headers["X-Result"])["protection"]["level"] == "reversible"


def test_default_shuffle_cannot_be_undone_with_seed_zero():
    from anonymize.shuffle import shuffle_region
    im, img = _upload(), cv2.imread(str(ROOT / "data" / "lena.jpg"))
    x, y, w, h = 200, 190, 150, 150

    def undo(**kw):
        out = cv2.imdecode(np.frombuffer(_render(im["id"], [BOX], method="shuffle", strength=24, expand=0, format="png",
                                                 **kw).content, np.uint8), cv2.IMREAD_COLOR)[y:y + h, x:x + w]
        back = np.empty_like(out).reshape(-1, 3)
        back[shuffle_region(np.arange(w * h).reshape(h, w), 24, 0).ravel()] = out.reshape(-1, 3)
        return cv2.absdiff(back.reshape(out.shape), img[y:y + h, x:x + w]).mean()
    assert undo(seed=0) == 0 and undo() > 5


# ---- başka siteden gelen istekler
@pytest.mark.parametrize("headers, ok", [
    ({}, True),                                               # curl, betik
    ({"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}, True),
    ({"Origin": "https://baska-site.example", "Sec-Fetch-Site": "cross-site"}, False),
    ({"Origin": "https://baska-site.example"}, False),        # Sec-Fetch-Site göndermeyen eski tarayıcı
    ({"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"}, False),   # aynı bilgisayardaki başka uygulama
    ({"Origin": "null"}, False),
])
def test_only_own_page_can_change_things(no_people, headers, ok):
    data = (ROOT / "data" / "lena.jpg").read_bytes()
    r = client.post("/api/people?name=a.jpg", content=data, headers={"Content-Type": "text/plain", **headers})
    assert r.status_code == (200 if ok else 403)
    assert len(client.get("/api/people").json()["people"]) == ok
    assert client.delete("/api/people/yok", headers=headers).status_code == (200 if ok else 403)
    assert client.get("/", headers=headers).status_code == 200


# ---- videoda ses
def _streams(path):
    import subprocess
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True).stderr
    return b"Audio:" in err, b"Video: h264" in err


@pytest.mark.parametrize("source_has_audio", [True, False])
def test_video_audio_only_when_asked(tmp_path, source_has_audio):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg yok")
    src = ROOT / "data" / "test_pan.mp4"
    if source_has_audio:
        src = tmp_path / "sesli.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(ROOT / "data" / "test_pan.mp4"), "-f", "lavfi", "-i", "sine=440",
                        "-shortest", "-c:v", "copy", "-c:a", "aac", str(src)], check=True)
    v = client.post("/api/videos?name=a.mp4", content=src.read_bytes()).json()
    for keep in (False, True):
        body = {"kinds": ["face"], "method": "mosaic", "strength": 16, "keep_audio": keep}
        assert client.post(f"/api/videos/{v['id']}/process", json=body).status_code == 200
        s = _wait(v["id"])
        out = tmp_path / f"o{keep}.mp4"
        out.write_bytes(client.get(f"/api/videos/{v['id']}/result").content)
        expected = keep and source_has_audio
        assert s["state"] == "done" and s["audio"] == expected and _streams(out) == (expected, True)
        assert len(_frames(out)) == s["frames"]              # ses kareleri kesmez


def test_photo_uses_fine_face_search_live_and_video_do_not(monkeypatch):
    used = []
    monkeypatch.setattr(server, "_run_detector", lambda name, img: used.append(name) or [])
    client.post(f"/api/images/{_upload()['id']}/detect")
    assert "yunet-fine" in used and "yunet" not in used
    used.clear()
    server._detect_live(["face", "plate", "screen"], None)
    assert used == ["yunet", "plate-fast", "screen-fast"]
    used.clear()
    server.KindsDetector(["face", "plate", "screen"]).detect(None)
    assert sorted(used) == ["plate", "screen", "yunet"]        # aynı anda aranır, sıra değişebilir


def test_photo_search_keeps_going_when_one_model_fails(monkeypatch):
    def run(name, img):
        if name == "plate":
            raise RuntimeError("bozuk")
        return [(1, 2, 3, 4)]
    monkeypatch.setattr(server, "_run_detector", run)
    monkeypatch.setattr(server, "screen_model", lambda: None)
    r = client.post(f"/api/images/{_upload()['id']}/detect").json()
    assert [b["kind"] for b in r["boxes"]] == ["face"] and list(r["errors"]) == ["plate"]
    with pytest.raises(RuntimeError):                         # videoda ise iş durur: sansürsüz çıkmasın
        server.KindsDetector(["face", "plate"]).detect(None)


def test_results_example_opens_from_folder_with_turkish_letters(tmp_path, monkeypatch):
    import shutil
    from web import results
    d = tmp_path / "Ödevler ğış" / "data"
    d.mkdir(parents=True)
    shutil.copy(ROOT / "data" / "lena.jpg", d)
    monkeypatch.setattr(results, "ROOT", d.parent)
    img, box = results._example()
    assert img.shape[2] == 3 and max(box[2:]) == results.REFERENCE_SIZE
