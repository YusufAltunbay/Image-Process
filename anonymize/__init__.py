from .adaptive import adaptive
from .filters import gaussian, mean, median
from .mosaic import mosaic, mosaic_region
from .motion import motion
from .shuffle import shuffle

METHODS = {
    "mosaic": mosaic,
    "gaussian": gaussian,
    "mean": mean,
    "median": median,
    "motion": motion,
    "shuffle": shuffle,
    "adaptive": adaptive,
}


def anonymize(img, boxes, method="mosaic", strength=16, **kwargs):
    """Ortak arayüz: detection modülünden gelen kutuları (x, y, w, h) seçilen yöntemle anonimleştirir."""
    if method not in METHODS:
        raise ValueError(f"Bilinmeyen yöntem: {method}. Seçenekler: {list(METHODS)}")
    return METHODS[method](img, boxes, strength, **kwargs)
