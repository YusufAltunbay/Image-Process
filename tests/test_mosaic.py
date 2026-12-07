import numpy as np
from anonymize import anonymize, mosaic_region


def test_block_is_uniform():
    img = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    out = mosaic_region(img, 8)
    assert (out[:8, :8] == out[0, 0]).all()


def test_outside_box_unchanged():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    out = anonymize(img, [(10, 10, 30, 30)], "mosaic", 8)
    assert (out[50:, 50:] == img[50:, 50:]).all()
    assert not (out[10:40, 10:40] == img[10:40, 10:40]).all()


def test_box_clipped_at_border():
    img = np.zeros((50, 50), dtype=np.uint8)
    out = anonymize(img, [(40, 40, 30, 30)], "mosaic", 8, expand=0.2)
    assert out.shape == img.shape
