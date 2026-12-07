import numpy as np

from anonymize import anonymize
from anonymize.mosaic import adaptive_block_size


def test_adaptive_block_size():
    assert adaptive_block_size(176, 249, 8) == 32
    assert adaptive_block_size(37, 48, 8) == 6
    assert adaptive_block_size(5, 5, 8) == 2  # min_block


def _blocks_along_row(region):
    """Bir satır boyunca renk değişim sayısı + 1 = yatay blok sayısı."""
    row = region[0].astype(int)
    return 1 + int(np.any(np.diff(row, axis=0) != 0, axis=1).sum())


def test_same_block_count_for_small_and_large_faces():
    # Yatay gradyan: her blok ortalaması farklı olur, bloklar ayırt edilebilir.
    grad = np.tile(np.arange(400, dtype=np.uint8)[None, :, None] // 2, (400, 1, 3))
    out = anonymize(grad, [(0, 0, 40, 40), (100, 100, 240, 240)], "mosaic", blocks=8)
    assert _blocks_along_row(out[0:40, 0:40]) == 8
    assert _blocks_along_row(out[100:340, 100:340]) == 8
