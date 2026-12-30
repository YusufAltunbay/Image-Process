"""Ekran ölçümü: COCO etiketi okuma, sayım ve parçalı indirme."""
import io
import json

import pytest

from evaluation.coco import ScreenImage, load_screens
from scripts import download_coco_screens as dl
from scripts.eval_screens import evaluate


def test_load_screens_maps_names_and_separates_crowds(tmp_path):
    f = tmp_path / "a.json"
    ann = lambda i, c, box, crowd=0: {"image_id": i, "category_id": c, "bbox": box, "iscrowd": crowd}  # noqa: E731
    f.write_text(json.dumps({
        "categories": [{"id": 72, "name": "tv"}, {"id": 77, "name": "cell phone"}, {"id": 62, "name": "chair"}],
        "images": [{"id": 1, "file_name": "1.jpg"}, {"id": 2, "file_name": "2.jpg"}],
        "annotations": [ann(1, 72, [1, 2, 30, 20]), ann(1, 77, [5, 5, 9, 9], 1), ann(1, 62, [0, 0, 5, 5]),
                        ann(2, 62, [0, 0, 5, 5])]}), encoding="utf-8")
    items = load_screens(f)
    # 62 COCO dosyasında sandalyedir, modelde tv: numaralar karışmamalı
    assert [(i.name, i.boxes, i.classes, i.ignore) for i in items] == [("1.jpg", [(1, 2, 30, 20)], ["tv"], [(5, 5, 9, 9)])]


def test_evaluate_counts_misses_false_boxes_and_filtered():
    item = ScreenImage("x", [(0, 0, 100, 80), (200, 0, 20, 30), (0, 200, 400, 50)], ["tv", "cell phone", "laptop"],
                       [(500, 500, 100, 100)])
    preds = [(0, 0, 100, 80), (0, 200, 400, 50), (500, 500, 100, 100), (300, 300, 50, 50)]
    r = evaluate([(None, item)], lambda img: preds)
    assert (r["found"], r["total"], r["false"], r["lost_to_shape_filter"]) == (1, 3, 1, 1)
    assert r["precision"] == 0.5 and r["groups"]["küçük (<32 px)"] == {"found": 0, "total": 1}


@pytest.mark.parametrize("status", [206, 200])
def test_remote_file_reads_only_requested_bytes(monkeypatch, status):
    data = bytes(range(200))

    class Reply(io.BytesIO):
        headers = {"Content-Length": str(len(data))}

    def urlopen(req, timeout):
        if req.get_method() == "HEAD":
            return Reply()
        a, b = map(int, req.get_header("Range")[6:].split("-"))
        r = Reply(data[a:b + 1])
        r.status = status
        return r
    monkeypatch.setattr(dl.urllib.request, "urlopen", urlopen)
    f = dl.RemoteFile("http://x")
    f.seek(-10, 2)
    if status == 200:                                  # sunucu Range'i yok sayarsa yanlış bayt okunmasın
        with pytest.raises(OSError):
            f.read(4)
        return
    assert f.read(4) == data[190:194] and f.read() == data[194:] and f.read(1) == b""
