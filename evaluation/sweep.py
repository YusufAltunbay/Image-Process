"""Yöntem x şiddet taraması: her kombinasyon için kalite metrikleri ve süre."""
import time

import pandas as pd

from anonymize import anonymize
from .metrics import box_metrics

# Planın şiddet aralıkları: mozaik blok 4-32, filtre çekirdeği 5-51.
DEFAULT_GRID = {
    "mosaic": [4, 8, 12, 16, 24, 32],
    "gaussian": [5, 11, 21, 31, 41, 51],
    "mean": [5, 11, 21, 31, 41, 51],
    "median": [5, 11, 21, 31, 41, 51],
    "motion": [5, 11, 21, 31, 41, 51],
    "shuffle": [4, 8, 12, 16, 24, 32],
}


def run_sweep(samples, grid=None, expand: float = 0.0, method_kwargs=None, extra_metrics=()) -> pd.DataFrame:
    """samples: [(img, boxes), ...]. grid: {yöntem: [şiddetler]}. method_kwargs: {yöntem: {kwargs}}.

    extra_metrics: her biri f(orig, anon, boxes) -> dict olan çağrılabilirler (ör. yeniden tanıma).
    Dönen DataFrame: örnek başına satır (image, method, strength, psnr_in, ssim_in, ssim_full, leak_px, ms, ...).
    """
    grid = DEFAULT_GRID if grid is None else grid
    method_kwargs = method_kwargs or {}
    rows = []
    for i, (img, boxes) in enumerate(samples):
        for method, strengths in grid.items():
            for s in strengths:
                kw = dict(method_kwargs.get(method, {}))
                kw.setdefault("expand", expand)
                t0 = time.perf_counter()
                out = anonymize(img, boxes, method, s, **kw)
                ms = (time.perf_counter() - t0) * 1000
                row = {"image": i, "method": method, "strength": s, "ms": ms,
                       **box_metrics(img, out, boxes, kw["expand"], kw.get("feather", 0.0),
                                         shape=kw.get("shape", "rect"))}
                for f in extra_metrics:
                    row.update(f(img, out, boxes))
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Yöntem ve şiddete göre ortalama (görüntüler üzerinden)."""
    df = df.replace([float("inf"), -float("inf")], float("nan"))  # ek metriklerdeki inf ortalamayı bozmasın
    cols = [c for c in df.columns if c not in ("image", "method", "strength")]
    return df.groupby(["method", "strength"], sort=False)[cols].mean(numeric_only=True).reset_index()
