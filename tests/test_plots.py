import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import markdown_table, plot_curves, plot_grid, plot_tradeoff
from evaluation.plots import COLORS, METHOD_ORDER

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(5)


def _df():
    rows = []
    for m in ("mosaic", "gaussian"):
        for s in (4, 16, 32):
            rows.append({"method": m, "strength": s, "rank1": 1 - s / 40, "ssim_in": 1 - s / 50, "n": 1})
    return pd.DataFrame(rows)


def test_colors_are_fixed_per_method_and_unique():
    assert len({COLORS[m] for m in METHOD_ORDER}) == len(METHOD_ORDER)
    assert COLORS["mosaic"] == "#257de0"      # sıra/filtre değişse de yöntemin rengi sabit


def test_plots_written(tmp_path):
    df = _df()
    plot_curves(df, "rank1", "tanıma", "t", tmp_path / "a.png", hline=0.05, hline_label="şans", ylim=(0, 1))
    plot_tradeoff(df, "ssim_in", "rank1", "x", "y", "t", tmp_path / "b.png", hline=0.05)
    img = RNG.integers(0, 256, (120, 120, 3), dtype=np.uint8)
    plot_grid(img, (30, 30, 60, 60), {"mosaic": [4, 16], "gaussian": [5, 21]}, tmp_path / "c.png", expand=0.2)
    for n in "abc":
        assert (tmp_path / f"{n}.png").stat().st_size > 2000


def test_plots_handle_nan_and_single_method(tmp_path):
    df = _df()[:3].copy()
    df.loc[2, "rank1"] = np.nan
    plot_curves(df, "rank1", "y", "t", tmp_path / "n.png")
    plot_tradeoff(df, "ssim_in", "rank1", "x", "y", "t", tmp_path / "m.png")


def test_markdown_table():
    md = markdown_table(pd.DataFrame({"a": [1, 2], "b": [0.12345, float("nan")]}))
    assert md.splitlines()[0] == "| a | b |" and "0.123" in md and "–" in md


def test_run_experiments_demo_end_to_end(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--demo", "--quick",
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    for f in ("quality.csv", "reid.csv", "safe_threshold.csv", "results.md", "curves_rank1.png", "tradeoff.png", "grid.png"):
        assert (tmp_path / f).exists(), f
    assert pd.read_csv(tmp_path / "reid.csv")["rank1"].between(0, 1).all()
    assert "gerçek bir yüz tanıma modeli değildir" in (tmp_path / "results.md").read_text(encoding="utf-8")


def test_empty_df_gives_clear_error(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        plot_curves(pd.DataFrame({"method": [], "strength": [], "rank1": []}), "rank1", "y", "t")


def test_cli_friendly_errors(tmp_path):
    import os
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    run_kw = dict(capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    base = [sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--out", str(tmp_path)]
    r = subprocess.run(base + ["--data", str(tmp_path / "yok")], **run_kw)
    assert r.returncode != 0 and "bulunamadı" in r.stderr and "Traceback" not in r.stderr
    r = subprocess.run(base, **run_kw)
    assert r.returncode != 0 and "--demo" in r.stderr
