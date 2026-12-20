"""Figures: wind arrows over the fire masks (SPEC §3.2 sanity check).

Image convention (shared with ``src/d4.py`` and ``src/wind.py``): row 0 is north, columns
increase eastwards, so a wind vector (u, v) is drawn as the pixel displacement
``(d_col, d_row) = (u, -v)``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from src.constants import PREV_FIRE_IDX, VECTOR_IDX

# Colors by role (reference palette of the dataviz guidelines, light mode).
COLORS = {
    "surface": "#ffffff",
    "unknown": "#e3e3e3",
    "fire_today": "#8c8c8c",
    "fire_new": "#f47230",
    "wind": "#257de0",
    "text": "#191919",
}
DPI = 300


def fire_rgb(prev: np.ndarray, y: np.ndarray) -> np.ndarray:
    """RGB image (H, W, 3) of the raw masks: unknown (-1 in either mask), fire today
    (``prev == 1``), new fire tomorrow (``y == 1`` and not burning today)."""
    img = np.empty(prev.shape + (3,))
    img[:] = to_rgb(COLORS["surface"])
    img[(prev == -1) | (y == -1)] = to_rgb(COLORS["unknown"])
    img[prev == 1] = to_rgb(COLORS["fire_today"])
    img[(y == 1) & (prev != 1)] = to_rgb(COLORS["fire_new"])
    return img


def plot_wind_arrows(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    ax,
    step: int = 8,
    px_per_ms: float = 1.5,
) -> None:
    """Draw one sample: fire masks with the wind (u, v) as arrows on a coarse grid.

    Args:
        x_raw: raw inputs (12, H, W) as written by ``prepare_data`` (wind in m/s).
        y_raw: raw target (H, W) in {-1, 0, 1}.
        ax: matplotlib axes.
        step: spacing of the arrow grid, in pixels.
        px_per_ms: arrow length in pixels per m/s (same for every panel).

    Arrows use ``angles="xy"`` in pixel coordinates with ``(d_col, d_row) = (u, -v)``:
    they follow the row 0 = north convention, which the figure is meant to check.
    """
    prev = x_raw[PREV_FIRE_IDX]
    iu, iv = VECTOR_IDX
    u, v = x_raw[iu], x_raw[iv]
    h, w = prev.shape
    ax.imshow(fire_rgb(prev, y_raw), origin="upper", interpolation="nearest")

    rows, cols = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    ax.quiver(
        cols, rows, u[rows, cols], -v[rows, cols],
        angles="xy", scale_units="xy", scale=1.0 / px_per_ms,
        color=COLORS["wind"], width=0.012, headwidth=3.5, headlength=4, headaxislength=3.5,
    )
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def legend_handles() -> list:
    """Legend entries matching ``plot_wind_arrows``."""
    return [
        Patch(color=COLORS["fire_today"], label="fire on day J"),
        Patch(color=COLORS["fire_new"], label="new fire on day J+1"),
        Patch(color=COLORS["unknown"], label="unknown (-1)"),
        Patch(color=COLORS["wind"], label="wind (u, v)"),
    ]
