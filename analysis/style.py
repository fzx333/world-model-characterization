"""Shared figure style, so every analysis script's plots look alike.

Colors are the dataviz reference palette (light surface). Categorical slots are
assigned in this fixed order by sorted series name, never cycled; past three
series, facet instead of adding hues.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GIB = 2**30
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]        # categorical slots 1-3
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
LINE = {"linewidth": 2, "solid_capstyle": "round"}
OOM_MARKER = {"marker": "X", "markersize": 9, "markeredgecolor": SURFACE,
              "markeredgewidth": 2, "linestyle": "none"}


def subplots(nrows: int = 1, ncols: int = 1, **kw):
    fig, axes = plt.subplots(nrows, ncols, facecolor=SURFACE, **kw)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        style_axes(ax)
    return fig, axes


def style_axes(ax) -> None:
    """Recessive hairline grid and axes, single y-scale."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10, color=TEXT)


def finish(fig, title: str, handles, labels, out: Path, ncol: int | None = None) -> Path:
    """Title on top, legend under it (one row unless `ncol` wraps it), then save. The header's space is
    a fraction of the figure height, capped in inches so tall figures don't leave a gap under it. A title with
    line breaks (for narrow figures) pushes the legend and panels down by a line each."""
    ncol = ncol or len(labels)
    rows = -(-len(labels) // ncol)
    h = fig.get_figheight()
    extra = 0.22 * title.count("\n") / h
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, max(0.95, 1 - 0.55 / h) - extra), ncol=ncol,
               frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, max(0.90 - 0.035 * (rows - 1), 1 - (0.75 + 0.25 * rows) / h) - extra))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out
