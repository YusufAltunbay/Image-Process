from .mosaic import mosaic, mosaic_region

METHODS = {"mosaic": mosaic}


def anonymize(img, boxes, method="mosaic", strength=16, **kwargs):
    """Ortak arayüz: detection modülünden gelen kutuları seçilen yöntemle anonimleştirir."""
    if method not in METHODS:
        raise ValueError(f"Bilinmeyen yöntem: {method}. Seçenekler: {list(METHODS)}")
    return METHODS[method](img, boxes, strength, **kwargs)
