"""Does the fire of NDWS spread downwind? (quoted in the poster)

For every new fire pixel (burning on day t+1, not on day t) within ``REACH`` pixels of the
fire of day t: cosine between the wind at the pixel and the direction from the nearest
burning pixel. The score of a sample is the mean over its new pixels: +1 straight downwind,
0 across, -1 upwind. Samples with fewer than 5 burning or 10 new pixels are left out.

Usage (from the repository root): ``python scripts/check_downwind.py [--best N]``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402

DATA = ROOT / "data" / "processed"
REACH = 16
STRONG = 6.0  # m/s


def downwind(prev: np.ndarray, new: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Mean cosine of one sample, ``nan`` if there are too few pixels."""
    rows, cols = np.nonzero(prev)
    new_rows, new_cols = np.nonzero(new)
    if len(rows) < 5 or len(new_rows) < 10:
        return np.nan
    east = new_cols[:, None] - cols
    north = rows - new_rows[:, None]  # row 0 = north
    dist = np.hypot(east, north)
    pick = np.arange(len(new_rows)), dist.argmin(1)
    near = dist[pick] <= REACH
    if near.sum() < 10:
        return np.nan
    wind = u[new_rows, new_cols], v[new_rows, new_cols]
    cos = (east[pick] * wind[0] + north[pick] * wind[1]) / (dist[pick] * np.hypot(*wind) + 1e-6)
    return float(cos[near].mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--best", type=int, default=0, help="list the N most downwind test samples")
    args = p.parse_args()
    for split in ("train", "val", "test"):
        x = np.load(DATA / f"{split}_x.npy", mmap_mode="r")
        y = np.load(DATA / f"{split}_y.npy")
        prev = np.asarray(x[:, PREV_FIRE_IDX]) == 1
        u, v = (np.asarray(x[:, i]) for i in VECTOR_IDX)
        new = (y == 1) & ~prev
        cos = np.array([downwind(*s) for s in zip(prev, new, u, v, strict=True)])
        ok = np.isfinite(cos)
        strong = ok & (np.hypot(u, v).mean((1, 2)) >= STRONG)
        print(f"{split:5s} {ok.sum()} samples: downwind (cos > 0) {(cos[ok] > 0).mean():.1%}, "
              f"mean cos {cos[ok].mean():+.3f}; wind >= {STRONG:g} m/s: {strong.sum()} samples, "
              f"{(cos[strong] > 0).mean():.1%}, {cos[strong].mean():+.3f}")
    order = np.argsort(-np.where(ok, cos, -2))[: args.best]
    for i in order:
        print(f"test {i}: cos {cos[i]:+.2f}, day t {prev[i].sum()} px, new {new[i].sum()} px")


if __name__ == "__main__":
    main()
