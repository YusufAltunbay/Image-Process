import numpy as np

from anonymize import anonymize
from anonymize.mosaic import adaptive_block_size


def test_adaptive_block_size():
    assert adaptive_block_size(176, 249, 8) == 32
    assert adaptive_block_size(37, 48, 8) == 6
    assert adaptive_block_size(5, 5, 8) == 2  # min_block


def _unique_blocks(region):
    return len(np.unique(region.reshape(-1, region.shape[-1]), axis=0))


def test_same_block_count_for_small_and_large_faces():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
    out = anonymize(img, [(0, 0, 40, 40), (100, 100, 240, 240)], "mosaic", blocks=8)
    assert _unique_blocks(out[0:40, 0:40]) == 64
    assert _unique_blocks(out[100:340, 100:340]) == 64
