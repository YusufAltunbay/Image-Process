import numpy as np
import pytest

from anonymize.mosaic import mosaic_region


def _loop_reference(region, b):
    out = region.copy()
    h, w = region.shape[:2]
    for y in range(0, h, b):
        for x in range(0, w, b):
            out[y:y + b, x:x + b] = region[y:y + b, x:x + b].mean(axis=(0, 1)).round().astype(region.dtype)
    return out


@pytest.mark.parametrize("shape", [(37, 48, 3), (64, 64, 3), (50, 31), (1, 1, 3)])
@pytest.mark.parametrize("b", [1, 3, 8, 16, 100])
def test_vectorized_matches_loop(shape, b):
    r = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    assert np.array_equal(mosaic_region(r, b), _loop_reference(r, b))
