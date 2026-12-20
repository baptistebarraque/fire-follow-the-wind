"""Checks of the image orientation of NDWS patches (row 0 = north), sample by sample.

The whole D4 convention (``src/d4.py``) and the wind conversion (``src/wind.py``) assume
that row 0 of an image is the north. Each function below returns a per-sample score whose
sign is **positive if the sample is consistent with row 0 = north**; the median over many
samples (and the fraction of positive scores) tells the orientation. ``nan`` when the
score is undefined (flat patch, no fire...).

* ``aspect_score``: vegetation is denser on north-facing slopes in the western US (less
  sun, more moisture). A slope faces north where the terrain rises towards the south.
* ``latitude_score``: at fixed elevation, the daily maximum temperature increases towards
  the south (about +0.6 K per degree of latitude, i.e. +0.005 K per 1 km row).
* ``downwind_score``: fire spreads with the wind. In NDWS this signal is weak (daily 4 km
  wind, daily 1 km fire masks) and is not enough to tell the orientation.

On the raw TFRecords the first two scores are negative for about 70 % of the patches: raw
row 0 is the south, hence the flip in ``src/prepare_data.py`` (``FLIP_ROWS``).
"""

from __future__ import annotations

import numpy as np

# 8-neighbour offsets (d_row, d_col) for the direction k * 45° counter-clockwise from east,
# with row 0 = north (a northward step decreases the row).
NEIGHBOURS = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]


def aspect_score(elevation: np.ndarray, ndvi: np.ndarray) -> float:
    """Correlation between NDVI and ``d elevation / d row`` over the interior pixels.

    With row 0 = north, ``d elevation / d row > 0`` means the terrain rises towards the
    south, i.e. a north-facing slope: expected positive.
    """
    g_row = np.gradient(np.asarray(elevation, dtype=np.float64), axis=0)[1:-1, 1:-1].ravel()
    n = np.asarray(ndvi, dtype=np.float64)[1:-1, 1:-1].ravel()
    if g_row.std() < 1e-9 or n.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(n, g_row)[0, 1])


def latitude_score(elevation: np.ndarray, tmmx: np.ndarray) -> float:
    """Slope of ``tmmx`` (K per row) in the regression ``tmmx ~ 1 + elevation + row + col``.

    With row 0 = north, rows increase towards the south, which is warmer: expected positive
    (about +0.005 K per row), once the lapse rate with elevation is removed.
    """
    t = np.asarray(tmmx, dtype=np.float64).ravel()
    if t.std() < 1e-9:
        return float("nan")
    h, w = np.shape(tmmx)
    rows, cols = np.mgrid[0:h, 0:w]
    a = np.column_stack([
        np.ones(h * w), np.asarray(elevation, dtype=np.float64).ravel(),
        rows.ravel(), cols.ravel(),
    ])
    return float(np.linalg.lstsq(a, t, rcond=None)[0][2])


def downwind_score(
    prev: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray, min_cells: int = 3
) -> float:
    """Ignition rate of the downwind neighbours minus that of the upwind neighbours.

    The patch-mean wind (u, v) is rounded to one of the 8 neighbour directions, drawn with
    ``(d_col, d_row) = (u, -v)``. For every pixel burning today (``prev == 1``), its downwind
    and upwind neighbours count when they are not burning today and known tomorrow
    (``y != -1``); the rate is the fraction of them burning tomorrow. Expected positive.
    """
    prev, y = np.asarray(prev), np.asarray(y)
    burning = prev == 1
    mean_u, mean_v = float(np.mean(u)), float(np.mean(v))
    if not burning.any() or mean_u == mean_v == 0.0:
        return float("nan")
    k = int(np.mod(np.rint(np.arctan2(mean_v, mean_u) / (np.pi / 4)), 8))
    d_row, d_col = NEIGHBOURS[k]
    new = np.pad((y == 1) & (prev == 0), 1)
    cand = np.pad((y != -1) & (prev == 0), 1)
    h, w = prev.shape

    def rate(dr: int, dc: int) -> float:
        window = (slice(1 + dr, 1 + dr + h), slice(1 + dc, 1 + dc + w))
        n_cand = int(cand[window][burning].sum())
        return new[window][burning].sum() / n_cand if n_cand >= min_cells else float("nan")

    return float(rate(d_row, d_col) - rate(-d_row, -d_col))
