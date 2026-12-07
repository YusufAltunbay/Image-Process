import numpy as np

from detection.tracking import TemplateTracker


def _scene(offset):
    rng = np.random.default_rng(1)
    bg = rng.integers(0, 256, (200, 300), dtype=np.uint8)
    img = np.roll(bg, offset, axis=1)
    return np.dstack([img] * 3)


def test_template_tracker_follows_shift():
    t = TemplateTracker(scale=1.0)
    t.init(_scene(0), (100, 80, 40, 40))
    ok, box = t.update(_scene(8))
    assert ok and box == (108, 80, 40, 40)


def test_template_tracker_keeps_box_when_lost():
    t = TemplateTracker(scale=1.0)
    t.init(_scene(0), (100, 80, 40, 40))
    ok, box = t.update(np.zeros((200, 300, 3), np.uint8))
    assert not ok and box == (100, 80, 40, 40)
