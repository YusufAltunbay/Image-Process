"""Piksel karıştırma: her block x block penceredeki pikselleri rastgele yer değiştirir."""
import numpy as np

from .core import apply_to_boxes


def shuffle_region(region: np.ndarray, block_size: int = 8, seed: int = 0) -> np.ndarray:
    """Her block x block penceredeki pikselleri rastgele yer değiştirir (tam bloklar toplu, vektörel;
    kenardaki eksik bloklar kendi boyutlarında). Aynı seed aynı sonucu verir."""
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size >= 1 olmalı")
    rng = np.random.default_rng(seed)
    out = region.copy()
    h, w = region.shape[:2]
    b = block_size
    nby, nbx = h // b, w // b
    hb, wb = nby * b, nbx * b
    if nby and nbx:  # tam bloklar: (nby, b, nbx, b, ...) -> (nby, nbx, b*b, ...), her bloğa ayrı permütasyon
        full = region[:hb, :wb]
        tail = full.shape[2:]
        blocks = full.reshape((nby, b, nbx, b) + tail).swapaxes(1, 2).reshape((nby, nbx, b * b) + tail)
        perm = np.argsort(rng.random((nby, nbx, b * b)), axis=-1)
        idx = perm.reshape(perm.shape + (1,) * len(tail))
        shuffled = np.take_along_axis(blocks, np.broadcast_to(idx, perm.shape + tail), axis=2)
        out[:hb, :wb] = shuffled.reshape((nby, nbx, b, b) + tail).swapaxes(1, 2).reshape((hb, wb) + tail)
    # kenar blokları (sağ şerit ve alt şerit): az sayıda, döngü yeterli
    for y in range(0, h, b):
        for x in range(0, w, b):
            if y < hb and x < wb:
                continue
            blk = region[y:y + b, x:x + b]
            flat = blk.reshape((-1,) + blk.shape[2:])
            out[y:y + b, x:x + b] = flat[rng.permutation(len(flat))].reshape(blk.shape)
    return out


def shuffle(img, boxes, strength=8, expand=0.0, shape="rect", feather=0.0, seed=0):
    """Piksel karıştırma. strength=blok boyutu. Aynı seed aynı sonucu verir.

    Dikkat: bloktaki piksel değerleri korunur ve seed bilinirse işlem geri alınabilir;
    güçlü mahremiyet için mozaik/Gauss ile birlikte değerlendirin.
    """
    return apply_to_boxes(img, boxes, lambda r: shuffle_region(r, strength, seed), expand, shape, feather)
