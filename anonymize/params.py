"""Yöntem adı + arayüz/CLI seçeneklerinden anonymize() çağrı parametrelerini üretir."""

import secrets

FILTERS = ("gaussian", "mean", "median")


def call_args(method, strength, shape="rect", feather=0.0, impl="cv", blocks=None, angle=0.0, seed=None,
              base="gaussian"):
    """Seçili yönteme uygun (strength, kwargs) üretir; yöntemin tanımadığı parametreyi iletmez."""
    kw = {"shape": shape, "feather": float(feather)}
    target = base if method == "adaptive" else method
    if target in FILTERS or target == "motion":
        kw["impl"] = impl
    if target == "motion":
        kw["angle"] = float(angle)
    if target == "shuffle":
        kw["seed"] = secrets.randbits(64) if seed is None else int(seed)  # bilinen tohumla karıştırma geri alınabilir
    if method == "mosaic" and blocks:
        kw["blocks"] = int(blocks)
    if method == "adaptive":
        kw["base"] = base
        return float(strength), kw
    if method in ("mosaic", "shuffle", *FILTERS, "motion"):
        strength = int(strength)
    return strength, kw
