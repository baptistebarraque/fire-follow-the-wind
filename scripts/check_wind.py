"""Wind and orientation sanity check (SPEC §3.2) on the processed data.

Outputs, from the files written by ``src/prepare_data.py``:

1. ``results/figures/wind_check.png``: about ten samples with the wind (u, v) as arrows over
   the fire masks of day J and J+1 (visual check). Arrows are drawn with row 0 = north
   (``d_row = -v``).
2. ``results/figures/orientation_check.png`` and a printed summary: distribution over the
   samples of the three scores of ``src/orientation.py``, each positive if the sample is
   consistent with row 0 = north. The aspect and latitude scores tell the orientation; the
   downwind score is reported but is too weak in NDWS to tell it.

Usage (from the repository root)::

    python scripts/check_wind.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.orientation import aspect_score, downwind_score, latitude_score  # noqa: E402
from src.visualize import COLORS, DPI, legend_handles, plot_wind_arrows  # noqa: E402

SCORES = {
    "aspect": "aspect: corr(NDVI, d elevation / d row)",
    "latitude": "latitude: tmmx slope (K / row)",
    "downwind": "downwind - upwind ignition rate",
}


def compute_scores(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-sample orientation scores (``nan`` where undefined), and the number of new fire
    pixels of each sample."""
    ie, ind, it = (CHANNELS.index(c) for c in ("elevation", "NDVI", "tmmx"))
    iu, iv = VECTOR_IDX
    out = {k: np.full(len(x), np.nan) for k in SCORES}
    out["n_new"] = np.zeros(len(x), dtype=int)
    for i in range(len(x)):
        xi, yi = np.asarray(x[i]), np.asarray(y[i])
        prev = xi[PREV_FIRE_IDX]
        out["aspect"][i] = aspect_score(xi[ie], xi[ind])
        out["latitude"][i] = latitude_score(xi[ie], xi[it])
        out["downwind"][i] = downwind_score(prev, yi, xi[iu], xi[iv])
        out["n_new"][i] = int(((yi == 1) & (prev == 0)).sum())
    return out


def summarize(scores: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    summary = {}
    for k in SCORES:
        s = scores[k][np.isfinite(scores[k])]
        s_nz = s[s != 0]
        summary[k] = {
            "n": len(s),
            "median": float(np.median(s)),
            "frac_pos": float(np.mean(s_nz > 0)) if len(s_nz) else float("nan"),
        }
    return summary


def plot_examples(x, y, idx_examples, out: Path, summary: dict) -> None:
    n = len(idx_examples)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 3.0 * nrows + 1.0),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    iu, iv = VECTOR_IDX
    for ax, i in zip(axes, idx_examples, strict=False):
        plot_wind_arrows(np.asarray(x[i]), np.asarray(y[i]), ax)
        speed = float(np.hypot(np.mean(x[i, iu]), np.mean(x[i, iv])))
        ax.set_title(f"#{i}   mean wind {speed:.1f} m/s", fontsize=8, color=COLORS["text"])
        ax.text(1.5, 2.5, "N", fontsize=7, fontweight="bold", color=COLORS["text"], va="top")
    a, lat = summary["aspect"], summary["latitude"]
    fig.suptitle(
        "Wind (u, v) over the fire masks, row 0 = north.  Orientation check: aspect score > 0 "
        f"in {a['frac_pos']:.0%} of the samples, latitude score > 0 in {lat['frac_pos']:.0%}",
        fontsize=9, color=COLORS["text"],
    )
    fig.legend(handles=legend_handles(), loc="outside lower center", ncol=4, fontsize=8,
               frameon=False)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_scores(scores: dict[str, np.ndarray], summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
    for ax, (k, label) in zip(axes, SCORES.items(), strict=True):
        s = scores[k][np.isfinite(scores[k])]
        lo, hi = np.percentile(s, [1, 99])
        lim = max(abs(lo), abs(hi))
        ax.hist(np.clip(s, -lim, lim), bins=60, range=(-lim, lim), color=COLORS["wind"],
                edgecolor=COLORS["surface"], linewidth=0.4)
        ax.axvline(0, color="#b0b0b0", lw=1)
        med = summary[k]["median"]
        ax.axvline(med, color=COLORS["text"], lw=1.5)
        ax.set_title(f"{label}\nmedian {med:+.3g}, > 0 in {summary[k]['frac_pos']:.0%} "
                     f"of {summary[k]['n']}", fontsize=8.5)
        ax.set_xlabel("values clipped to the 1-99 % range (end bins)", fontsize=7.5,
                      color="#666666")
        ax.set_yticks([])
        ax.tick_params(labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Per-sample orientation scores (positive = consistent with row 0 = north)",
                 fontsize=10)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Wind and orientation sanity check (SPEC §3.2)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--split", default="train")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "figures")
    p.add_argument("--n-examples", type=int, default=10)
    p.add_argument("--min-new-examples", type=int, default=20,
                   help="minimum new fire pixels for the plotted examples")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    x = np.load(args.data_dir / f"{args.split}_x.npy", mmap_mode="r")
    y = np.load(args.data_dir / f"{args.split}_y.npy", mmap_mode="r")
    scores = compute_scores(x, y)
    summary = summarize(scores)
    print(f"orientation scores on {args.split} (positive = consistent with row 0 = north):")
    for k, label in SCORES.items():
        s = summary[k]
        print(f"  {label:42s} median {s['median']:+.4g}   > 0 in {s['frac_pos']:.1%} "
              f"of {s['n']} samples")

    candidates = np.flatnonzero(scores["n_new"] >= args.min_new_examples)
    rng = np.random.default_rng(args.seed)
    k = min(args.n_examples, len(candidates))
    examples = np.sort(rng.choice(candidates, size=k, replace=False))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_examples(x, y, examples, args.out_dir / "wind_check.png", summary)
    plot_scores(scores, summary, args.out_dir / "orientation_check.png")
    print(f"figures written to {args.out_dir}")


if __name__ == "__main__":
    main()
