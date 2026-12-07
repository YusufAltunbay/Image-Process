"""Piksel karıştırma: her block x block penceredeki pikselleri rastgele yer değiştirir."""
import numpy as np

from .core import apply_to_boxes


def shuffle_region(region: np.ndarray, block_size: int = 8, seed: int = 0) -> np.ndarray:
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size >= 1 olmalı")
    rng = np.random.default_rng(seed)
    out = region.copy()
    h, w = region.shape[:2]
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            blk = region[y:y + block_size, x:x + block_size]
            flat = blk.reshape((-1,) + blk.shape[2:])
            out[y:y + block_size, x:x + block_size] = flat[rng.permutation(len(flat))].reshape(blk.shape)
    return out


def shuffle(img, boxes, strength=8, expand=0.0, shape="rect", feather=0.0, seed=0):
    """Piksel karıştırma. strength=blok boyutu. Aynı seed aynı sonucu verir.

    Dikkat: bloktaki piksel değerleri korunur ve seed bilinirse işlem geri alınabilir;
    güçlü mahremiyet için mozaik/Gauss ile birlikte değerlendirin.
    """
    return apply_to_boxes(img, boxes, lambda r: shuffle_region(r, strength, seed), expand, shape, feather)
