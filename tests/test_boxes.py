from detection.boxes import clip_box, expand_box, iou, merge_overlapping, prepare_boxes


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9


def test_clip_and_expand():
    assert clip_box((-5, -5, 20, 20), 10, 10) == (0, 0, 10, 10)
    assert clip_box((50, 50, 5, 5), 10, 10) is None
    assert expand_box((10, 10, 20, 20), 0.2, 100, 100) == (8, 8, 24, 24)
    assert expand_box((0, 0, 20, 20), 0.5, 100, 100) == (0, 0, 25, 25)


def test_merge_keeps_separate_faces():
    boxes = [(0, 0, 10, 10), (1, 1, 10, 10), (50, 50, 10, 10)]
    merged = merge_overlapping(boxes)
    assert len(merged) == 2
    assert (0, 0, 11, 11) in merged


def test_prepare_boxes():
    out = prepare_boxes([(10, 10, 20, 20), (90, 90, 20, 20)], 100, 100, expand=0.2)
    assert len(out) == 2
    assert all(x >= 0 and y >= 0 and x + w <= 100 and y + h <= 100 for x, y, w, h in out)
