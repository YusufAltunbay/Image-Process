"""Rapor grafikleri (matplotlib, PNG).

Tasarım kuralları: yöntem rengi YÖNTEME bağlıdır (sabit sıra, sıralamaya göre değişmez); tek eksen
(çift y ekseni yok); çizgi 2 px, işaret ≥ 8 px ve her yöntemin kendi işaret şekli (renk körlüğü için
ikincil kodlama); legend ve çizgi ucunda doğrudan etiket; ızgara silik; metin her zaman metin renginde.
Renkler doğrulanmış varsayılan paletten (ilk 6 yuva, adjacent CVD/normal-vision kontrolü geçti).
"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from anonymize import anonymize  # noqa: E402
from anonymize.core import clip_box  # noqa: E402

METHOD_ORDER = ["mosaic", "gaussian", "mean", "median", "motion", "shuffle", "adaptive"]
COLORS = {"mosaic": "#257de0", "gaussian": "#f47230", "mean": "#00b894", "median": "#f2a600",
          "motion": "#ee7fac", "shuffle": "#008a17", "adaptive": "#6a4ce2"}
MARKERS = {"mosaic": "o", "gaussian": "s", "mean": "^", "median": "D", "motion": "v", "shuffle": "h", "adaptive": "X"}
X_LABELS = {"mosaic": "blok boyutu (px)", "shuffle": "blok boyutu (px)", "gaussian": "çekirdek boyutu (px)",
            "mean": "çekirdek boyutu (px)", "median": "çekirdek boyutu (px)", "motion": "çizgi uzunluğu (px)",
            "adaptive": "kısa kenara oran"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
_MS = 6  # işaret çapı (pt) ≈ 8 px


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _methods(df):
    present = list(dict.fromkeys(df["method"]))
    return [m for m in METHOD_ORDER if m in present] + [m for m in present if m not in METHOD_ORDER]


def _color(m):
    return COLORS.get(m, "#666666")


def _finish(fig, path):
    if path:
        fig.savefig(path, dpi=110, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_curves(df, y, ylabel, title, path=None, hline=None, hline_label=None, ylim=None):
    """Yöntem başına bir panel (ortak y ekseni): y değeri ~ şiddet. Şiddet birimleri yöntemler
    arasında farklı olduğundan (blok vs çekirdek) her panelin kendi x ekseni vardır."""
    methods = _methods(df)
    if not methods:
        raise ValueError("df boş: çizilecek yöntem yok")
    n = len(methods)
    ncols = min(3, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, m in zip(axes.ravel(), methods):
        ax.set_visible(True)
        _style(ax)
        g = df[df["method"] == m].sort_values("strength")
        ax.plot(g["strength"], g[y], color=_color(m), marker=MARKERS.get(m, "o"), markersize=_MS, linewidth=2,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        if hline is not None:
            ax.axhline(hline, color=INK2, linewidth=1, linestyle="--")
            if hline_label:
                ax.annotate(hline_label, (g["strength"].min(), hline), textcoords="offset points", xytext=(2, 4),
                            color=INK2, fontsize=8, va="bottom")
        last = g.iloc[-1]
        if np.isfinite(last[y]):
            ax.margins(x=0.14)  # son nokta etiketine yer aç
            ax.annotate(f"{last[y]:.2f}", (last["strength"], last[y]), textcoords="offset points", xytext=(7, 0),
                        ha="left", va="center", fontsize=8, color=INK)
        ax.set_title(m, color=INK, fontsize=11, loc="left")
        ax.set_xlabel(X_LABELS.get(m, "şiddet"), fontsize=9)
        if ylim:
            ax.set_ylim(*ylim)
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel(ylabel, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    return _finish(fig, path)


def plot_tradeoff(df, x, y, xlabel, ylabel, title, path=None, hline=None, hline_label=None):
    """Tüm yöntemler tek ortak eksende: x = görüntü benzerliği, y = tanınma. Sağ-alt = hem benzer hem korumalı."""
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURFACE)
    _style(ax)
    for m in _methods(df):
        g = df[df["method"] == m].sort_values("strength")
        ax.plot(g[x], g[y], color=_color(m), marker=MARKERS.get(m, "o"), markersize=_MS, linewidth=2,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=m)
        end = g.iloc[-1]
        if np.isfinite(end[x]) and np.isfinite(end[y]):
            ax.annotate(m, (end[x], end[y]), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
    if hline is not None:
        ax.axhline(hline, color=INK2, linewidth=1, linestyle="--")
        if hline_label:
            ax.annotate(hline_label, (ax.get_xlim()[0], hline), textcoords="offset points", xytext=(2, 4),
                        color=INK2, fontsize=8, va="bottom")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, color=INK, fontsize=13, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")
    fig.tight_layout()
    return _finish(fig, path)


def plot_grid(img, box, grid, path=None, margin=0.5, **kwargs):
    """Görsel örnek ızgarası: satır = yöntem, sütun = şiddet. grid: {yöntem: [şiddetler]} (sütun sayısı en uzun listeye göre).
    Orijinal ilk sütundur. kwargs (expand, shape, feather, ...) anonymize'a iletilir."""
    H, W = img.shape[:2]
    x, y, w, h = box
    cx1, cy1, cx2, cy2 = clip_box((x, y, w, h), img.shape, margin)
    methods = [m for m in METHOD_ORDER if m in grid] + [m for m in grid if m not in METHOD_ORDER]
    ncols = 1 + max(len(v) for v in grid.values())
    fig, axes = plt.subplots(len(methods), ncols, figsize=(1.9 * ncols, 1.9 * len(methods) + 0.4), squeeze=False,
                             facecolor=SURFACE)
    for ax in axes.ravel():
        ax.axis("off")

    def show(ax, im):
        im = im[cy1:cy2, cx1:cx2]
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap="gray")

    for r, m in enumerate(methods):
        show(axes[r, 0], img)
        if r == 0:
            axes[r, 0].set_title("orijinal", fontsize=9, color=INK)
        axes[r, 0].text(-0.05, 0.5, m, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10, color=INK)
        for c, s in enumerate(grid[m], start=1):
            out = anonymize(img, [box], m, s, **kwargs)
            show(axes[r, c], out)
            axes[r, c].set_title(str(s), fontsize=9, color=INK)
    fig.tight_layout()
    return _finish(fig, path)


def markdown_table(df, floatfmt=".3f") -> str:
    """DataFrame -> Markdown tablo (tabulate bağımlılığı olmadan)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
