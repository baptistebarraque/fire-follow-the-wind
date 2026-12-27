"""Figures of the project (SPEC §9), saved at 300 DPI in ``results/figures/``.

* ``plot_wind_arrows``: wind arrows over the fire masks (SPEC §3.2 sanity check).
* ``plot_R_map``: spread rate R(x) learned by a Huygens model, with its push direction
  w(x) as arrows and the elevation as contours.
* ``plot_probability``: predicted fire probability, with the outlines of the fire of day J
  and of day J+1.
* ``plot_data_curves`` / ``plot_gain_curves``: metric against the fraction of training
  data, one line per model (mean and min-max over seeds), and the gain over the U-Net at
  the same seed (SPEC §5.2 hypothesis: the gap grows when data is scarce).

Image convention (shared with ``src/d4.py`` and ``src/wind.py``): row 0 is north, columns
increase eastwards, so a vector (u, v) (wind, or learned w) is drawn as the pixel
displacement ``(d_col, d_row) = (u, -v)``.

Command line (from the repository root)::

    python src/visualize.py curves                                  # results/metrics.csv
    python src/visualize.py curves --csv results/test_metrics.csv --split test
    python src/visualize.py fields runs/<run_name>                  # test split, 4 samples
    python src/visualize.py fields runs/<run_name> --indices 12 40 --split val
    python src/visualize.py fields runs/<run_name> --samples typical  # median new fire
    python src/visualize.py fields results/kaggle/runs/<run_name> --override data.dir=data/processed

``curves`` keeps the rows of one loss (``--loss``, default the chosen ``bce-w3.0``) and,
for a repeated (model, fraction, seed), the last row of the file. ``fields`` shows, for the
samples with the most new fire pixels (``--samples hard``, the default), with the median
number (``--samples typical``) or ``--indices``: the input (fire masks and wind),
R(x) and w(x) for a Huygens model, and the predicted probability.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.constants import BASELINES, CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402

# Colors by role (reference palette of the dataviz guidelines, light mode).
COLORS = {
    "surface": "#ffffff",
    "unknown": "#e3e3e3",
    "fire_today": "#8c8c8c",
    "fire_new": "#f47230",
    "wind": "#257de0",
    "text": "#191919",
    "text_2": "#666666",
    "grid": "#e6e6e6",
    "contour": "#7a7a7a",
}
DPI = 300
FIGURES = ROOT / "results" / "figures"

# Sequential maps, one hue light -> dark: R (orange) and probability (blue).
R_CMAP = LinearSegmentedColormap.from_list("R", ["#fff4ec", "#f59a6a", "#e0601f", "#9c3c0c"])
S_CMAP = LinearSegmentedColormap.from_list("s", ["#f7f4fb", "#b9a6e0", "#6a4ce2", "#2f1d75"])
PROB_CMAP = LinearSegmentedColormap.from_list("prob", ["#f5f9ff", "#84b9f3", "#257de0",
                                                       "#0e3d7e"])

# Model series of the data curves: fixed color and marker per model, never by rank.
# Key: (model name, D4 augmentation).
SERIES = {
    ("unet", False): ("U-Net", "#257de0", "o"),
    ("unet", True): ("U-Net + D4 augmentation", "#f47230", "s"),
    ("equi", False): ("equivariant U-Net (A)", "#00b894", "D"),
    ("unet_huygens", False): ("U-Net + Huygens (B)", "#f2a600", "^"),
    ("equi_huygens", False): ("A + B", "#ee7fac", "v"),
}
# Slots for any other variant (K, extinction, ...), in order of appearance.
EXTRA_SLOTS = [("#008a17", "P"), ("#6a4ce2", "X"), ("#ec4647", "h")]
HUYGENS = ("unet_huygens", "equi_huygens")
DEFAULT_HUYGENS = {"K": "16", "extinction": "True", "spot_ignition": "False"}
REFERENCE = ("unet", False, None)
METRIC_NAMES = {
    "auc_pr": "AUC-PR",
    "auc_pr_ignition": "AUC-PR ignition",
    "f1": "F1",
    "iou": "IoU",
    "brier": "Brier score",
    "auc_pr_changed": "AUC-PR changed",
}


# --------------------------------------------------------------------------------------
# Fire masks and fields
# --------------------------------------------------------------------------------------


def fire_rgb(prev: np.ndarray, y: np.ndarray) -> np.ndarray:
    """RGB image (H, W, 3) of the raw masks: unknown (-1 in either mask), fire today
    (``prev == 1``), new fire tomorrow (``y == 1`` and not burning today)."""
    img = np.empty(prev.shape + (3,))
    img[:] = to_rgb(COLORS["surface"])
    img[(prev == -1) | (y == -1)] = to_rgb(COLORS["unknown"])
    img[prev == 1] = to_rgb(COLORS["fire_today"])
    img[(y == 1) & (prev != 1)] = to_rgb(COLORS["fire_new"])
    return img


def _frame(ax, h: int, w: int) -> None:
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def _arrows(ax, u: np.ndarray, v: np.ndarray, step: int, px_per_unit: float, color: str,
            width: float = 0.012) -> None:
    """Vector field (u, v) as arrows on a grid of spacing ``step``, row 0 = north."""
    h, w = u.shape
    rows, cols = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    ax.quiver(
        cols, rows, u[rows, cols], -v[rows, cols],
        angles="xy", scale_units="xy", scale=1.0 / px_per_unit,
        color=color, width=width, headwidth=3.5, headlength=4, headaxislength=3.5,
    )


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
    h, w = prev.shape
    ax.imshow(fire_rgb(prev, y_raw), origin="upper", interpolation="nearest")
    _arrows(ax, x_raw[iu], x_raw[iv], step, px_per_ms, COLORS["wind"])
    _frame(ax, h, w)


def plot_R_map(
    R: np.ndarray,
    wind: np.ndarray,
    elevation: np.ndarray | None,
    ax,
    step: int = 8,
    vmax: float | None = None,
    px_per_unit: float | None = None,
    prev: np.ndarray | None = None,
):
    """Spread rate ``R`` (H, W) as a sequential map, the vector field ``wind`` (2, H, W)
    (u, v) as arrows, and ``elevation`` (H, W) as thin contours.

    ``wind`` is the push direction w(x) learned by a Huygens model (or any (u, v) field).
    ``px_per_unit``: arrow length in pixels per unit of |w|; default: the longest arrow of
    the panel spans ``step`` pixels. ``prev``: optional day-J fire, drawn as an outline.
    Returns the image (for a colorbar).
    """
    h, w = R.shape
    im = ax.imshow(R, cmap=R_CMAP, vmin=0.0, vmax=vmax if vmax is not None else R.max(),
                   origin="upper", interpolation="nearest")
    if elevation is not None and np.ptp(elevation) > 0:
        ax.contour(elevation, levels=6, colors=COLORS["contour"], linewidths=0.5,
                   alpha=0.8)
    if prev is not None and (prev == 1).any():
        ax.contour(prev == 1, levels=[0.5], colors=COLORS["text"], linewidths=0.9)
    if px_per_unit is None:
        norm = np.hypot(wind[0], wind[1]).max()
        px_per_unit = step / norm if norm > 0 else 1.0
    _arrows(ax, wind[0], wind[1], step, px_per_unit, COLORS["text"], width=0.010)
    _frame(ax, h, w)
    return im


def plot_spot_map(s_map: np.ndarray, prev: np.ndarray, y_raw: np.ndarray, ax,
                  vmin: float = 1e-4):
    """Spontaneous ignition probability ``s`` (H, W) of a Huygens model, log scale from
    ``vmin`` to 1, with the outlines of the fire of day J and of day J+1. Returns the
    image (for a colorbar)."""
    from matplotlib.colors import LogNorm

    h, w = s_map.shape
    im = ax.imshow(np.clip(s_map, vmin, 1.0), cmap=S_CMAP, norm=LogNorm(vmin, 1.0),
                   origin="upper", interpolation="nearest")
    if (prev == 1).any():
        ax.contour(prev == 1, levels=[0.5], colors=COLORS["text"], linewidths=0.9)
    if (y_raw == 1).any():
        ax.contour(y_raw == 1, levels=[0.5], colors=COLORS["fire_new"], linewidths=1.0)
    _frame(ax, h, w)
    return im


def plot_probability(prob: np.ndarray, prev: np.ndarray, y_raw: np.ndarray, ax):
    """Predicted fire probability (H, W) on [0, 1], with the outline of the fire of day J
    (dark) and of day J+1 (orange); unknown target pixels (-1) are hatched in gray.
    Returns the image (for a colorbar)."""
    h, w = prob.shape
    im = ax.imshow(prob, cmap=PROB_CMAP, vmin=0.0, vmax=1.0, origin="upper",
                   interpolation="nearest")
    if (y_raw == -1).any():
        ax.contourf(y_raw == -1, levels=[0.5, 1.5], colors="none", hatches=["////"])
    if (prev == 1).any():
        ax.contour(prev == 1, levels=[0.5], colors=COLORS["text"], linewidths=0.9)
    if (y_raw == 1).any():
        ax.contour(y_raw == 1, levels=[0.5], colors=COLORS["fire_new"], linewidths=1.2)
    _frame(ax, h, w)
    return im


def legend_handles() -> list:
    """Legend entries matching ``plot_wind_arrows``."""
    return [
        Patch(color=COLORS["fire_today"], label="fire on day J"),
        Patch(color=COLORS["fire_new"], label="new fire on day J+1"),
        Patch(color=COLORS["unknown"], label="unknown (-1)"),
        Patch(color=COLORS["wind"], label="wind (u, v)"),
    ]


# --------------------------------------------------------------------------------------
# Data curves
# --------------------------------------------------------------------------------------


def load_results(path: str | Path, loss: str | None = "bce-w3.0",
                 split: str | None = None) -> list[dict]:
    """Rows of a results CSV (``train.CSV_COLUMNS``) of one ``loss`` and ``split`` (None:
    any). For a repeated (series, fraction, seed), only the last row of the file is kept."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if (loss is None or r["loss"] == loss)
            and (split is None or r["split"] == split)]
    last = {}
    for r in rows:
        last[(series_key(r), r["fraction"], r["seed"])] = r
    return list(last.values())


def series_key(row: dict) -> tuple:
    """(model, augment_d4, Huygens options or None): the Huygens options only count for
    Huygens models, and only when they differ from the defaults."""
    model, aug = row["model"], row["augment_d4"] == "True"
    options = None
    if model in HUYGENS:
        diff = tuple((k, row[k]) for k in DEFAULT_HUYGENS if row[k] != DEFAULT_HUYGENS[k])
        options = diff or None
    return model, aug, options


def series_style(keys: list[tuple]) -> dict[tuple, tuple[str, str, str]]:
    """Label, color and marker of each series: the fixed ones of ``SERIES``, then the
    ``EXTRA_SLOTS`` in order of appearance."""
    styles, extra = {}, iter(EXTRA_SLOTS)
    for key in keys:
        model, aug, options = key
        if options is None and (model, aug) in SERIES:
            styles[key] = SERIES[(model, aug)]
            continue
        if (model, aug) in SERIES:
            base = SERIES[(model, aug)][0]
        elif aug and (model, False) in SERIES:
            base = f"{SERIES[(model, False)][0]} + D4 augmentation"
        else:
            base = f"{model}{' + D4' if aug else ''}"
        label = base + "".join(f", {k}={v}" for k, v in options or ())
        try:
            color, marker = next(extra)
        except StopIteration:
            raise ValueError("more than 8 series: filter the CSV or split the figure") from None
        styles[key] = (label, color, marker)
    return styles


def curve_stats(rows: list[dict], metric: str) -> dict[tuple, dict[float, tuple]]:
    """``{series: {fraction: (mean, min, max, n_seeds)}}`` for the trained models."""
    values: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["model"] not in BASELINES:
            values[series_key(r)][float(r["fraction"])].append(float(r[metric]))
    return {k: {f: (float(np.mean(v)), min(v), max(v), len(v)) for f, v in sorted(d.items())}
            for k, d in values.items()}


def gain_stats(rows: list[dict], metric: str,
               reference: tuple = REFERENCE) -> dict[tuple, dict[float, tuple]]:
    """Difference to the ``reference`` series at the same fraction and seed:
    ``{series: {fraction: (mean, min, max, n_pairs)}}`` (pairs without reference skipped)."""
    ref = {(float(r["fraction"]), r["seed"]): float(r[metric])
           for r in rows if series_key(r) == reference}
    diffs: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = series_key(r)
        pair = (float(r["fraction"]), r["seed"])
        if r["model"] not in BASELINES and key != reference and pair in ref:
            diffs[key][pair[0]].append(float(r[metric]) - ref[pair])
    return {k: {f: (float(np.mean(v)), min(v), max(v), len(v)) for f, v in sorted(d.items())}
            for k, d in diffs.items()}


def _style_axis(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=COLORS["text"], fontweight="bold",
                 pad=16 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8,
                color=COLORS["text_2"], va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=COLORS["text_2"], labelsize=8)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _fraction_axis(ax, fractions: list[float]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(fractions, [f"{100 * f:g} %" for f in fractions])
    ax.minorticks_off()
    ax.set_xlim(min(fractions) / 1.25, max(fractions) * 1.25)
    ax.set_xlabel("fraction of the training data", fontsize=8, color=COLORS["text_2"])


def _draw_series(ax, stats: dict, styles: dict) -> None:
    """Mean line with markers, min-max bar per fraction; series dodged sideways (log x)."""
    keys = list(stats)
    for i, key in enumerate(keys):
        label, color, marker = styles[key]
        dodge = 1.0 + 0.035 * (i - (len(keys) - 1) / 2)
        f = np.array(list(stats[key]))
        mean, lo, hi = (np.array([stats[key][x][j] for x in f]) for j in range(3))
        ax.vlines(f * dodge, lo, hi, color=color, linewidth=1.5, alpha=0.6, zorder=2)
        ax.plot(f * dodge, mean, color=color, linewidth=2, marker=marker, markersize=6,
                markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)


def plot_data_curves(rows_or_csv, metric: str = "auc_pr", ax=None, styles=None, **load_kw):
    """Metric against the training fraction, one line per model (mean over seeds, bar:
    min-max). Each baseline (``BASELINES``: persistence, position prior), which does not
    train, is a horizontal dashed line when it is near the models, else a note at the
    bottom (a line far below would flatten the curves).
    ``rows_or_csv``: rows of ``load_results`` or a CSV path (``load_kw`` passed on).
    Returns the axes."""
    import matplotlib.pyplot as plt

    rows = (load_results(rows_or_csv, **load_kw) if isinstance(rows_or_csv, (str, Path))
            else rows_or_csv)
    stats = curve_stats(rows, metric)
    if not stats:
        raise ValueError(f"no trained run in the rows (metric {metric!r})")
    styles = styles or series_style(list(stats))
    ax = ax or plt.gca()
    name = METRIC_NAMES.get(metric, metric)
    _style_axis(ax, name, "mean of the seeds; bar: min-max")
    _draw_series(ax, stats, styles)
    lo, hi = ax.get_ylim()  # range of the models
    span = hi - lo
    notes = []
    for model, style in zip(BASELINES, ("--", ":"), strict=True):
        base = [float(r[metric]) for r in rows if r["model"] == model]
        if not base:
            continue
        if lo - span <= base[-1] <= hi + span:  # the line extends the axis if needed
            ax.axhline(base[-1], color=COLORS["text_2"], linestyle=style, linewidth=1.2)
            ax.text(0.01, base[-1], f" {model} {base[-1]:.3f}", fontsize=7.5,
                    color=COLORS["text_2"], va="bottom", transform=ax.get_yaxis_transform())
        else:
            notes.append(f"{model} {base[-1]:.3f} "
                         f"({'below' if base[-1] < lo else 'above'} the axis)")
    if notes:  # free strip below everything drawn, lines included
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom - 0.12 * (top - bottom), top)
        ax.text(0.01, 0.02, ";  ".join(notes), fontsize=7.5, color=COLORS["text_2"],
                transform=ax.transAxes)
    _fraction_axis(ax, sorted({f for d in stats.values() for f in d}))
    return ax


def plot_gain_curves(rows: list[dict], metric: str = "auc_pr", ax=None, styles=None,
                     reference: tuple = REFERENCE):
    """Difference of each model to the U-Net at the same fraction and seed (mean, bar:
    min-max over seeds). Above 0: better than the U-Net. Returns the axes."""
    import matplotlib.pyplot as plt

    stats = gain_stats(rows, metric, reference)
    ax = ax or plt.gca()
    name = METRIC_NAMES.get(metric, metric)
    _style_axis(ax, f"{name}: gain over the U-Net", "same fraction and seed; above 0: better")
    ax.axhline(0, color=COLORS["text_2"], linewidth=1.2, zorder=1)
    if stats:
        styles = styles or series_style(list(stats))
        _draw_series(ax, stats, styles)
        _fraction_axis(ax, sorted({f for d in stats.values() for f in d}))
    else:
        ax.text(0.5, 0.5, "no model to compare with the U-Net", transform=ax.transAxes,
                ha="center", color=COLORS["text_2"], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    return ax


def figure_data_curves(csv_path: str | Path, out: str | Path, loss: str | None = "bce-w3.0",
                       split: str | None = "val",
                       metrics: tuple[str, ...] = ("auc_pr", "auc_pr_ignition")) -> Path:
    """One panel per metric, plus the gain over the U-Net on the first metric."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_results(csv_path, loss, split)
    keys = list(curve_stats(rows, metrics[0]))
    styles = series_style(keys)
    fig, axes = plt.subplots(1, len(metrics) + 1, figsize=(5.2 * (len(metrics) + 1), 4.6))
    for ax, metric in zip(axes, metrics, strict=False):
        plot_data_curves(rows, metric, ax, styles)
    plot_gain_curves(rows, metrics[0], axes[-1], styles)
    handles = [Line2D([], [], color=c, marker=m, linewidth=2, markeredgecolor="white",
                      label=lab) for lab, c, m in (styles[k] for k in keys)]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
               frameon=False, fontsize=8.5, labelcolor=COLORS["text"])
    what = f"{split} split" if split else "all splits"
    fig.suptitle(f"Effect of the amount of training data ({what}, loss {loss})", x=0.01,
                 ha="left", fontsize=12, color=COLORS["text"], fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Fields of a trained run
# --------------------------------------------------------------------------------------


def _raw_split(cfg: dict, split: str, dataset) -> tuple[np.ndarray, np.ndarray]:
    """Raw inputs and targets of ``split`` (memory maps), or, for fake data, the samples
    themselves (the targets with -1 where invalid)."""
    from src.train import resolve_path

    if cfg["data"]["fake"]:
        xs = np.stack([dataset[i]["x"].numpy() for i in range(len(dataset))])
        ys = np.stack([np.where(dataset[i]["valid"].numpy(), dataset[i]["y"].numpy(), -1)
                       for i in range(len(dataset))])
        return xs, ys
    data_dir = resolve_path(cfg["data"]["dir"])
    return (np.load(data_dir / f"{split}_x.npy", mmap_mode="r"),
            np.load(data_dir / f"{split}_y.npy", mmap_mode="r"))


# Kinds of samples of the fields figure, and how its title names them.
SAMPLE_KINDS = {
    "hard": "hard examples: most new fire pixels",
    "typical": "typical examples: median number of new fire pixels",
}


def pick_samples(x_raw: np.ndarray, y_raw: np.ndarray, n: int,
                 max_overlap: float = 0.3, kind: str = "hard") -> list[int]:
    """Indices of ``n`` samples, ranked by their number of new fire pixels (burning on day
    J+1, not on day J), skipping near-duplicates: NDWS holds overlapping patches of the
    same fire, so a sample whose day-J+1 fire mask has an IoU above ``max_overlap`` with
    an already chosen one, at the best relative shift, is left out.

    ``kind="hard"``: the most new fire pixels first (large jumps of the fire, where the
    models are the weakest). ``kind="typical"``: among the samples with fire on day J and
    new fire on day J+1, the closest to the median number of new fire pixels first."""
    if kind not in SAMPLE_KINDS:
        raise ValueError(f"unknown kind of samples {kind!r}, expected one of "
                         f"{sorted(SAMPLE_KINDS)}")
    ys = [(np.asarray(y_raw[i]) == 1) for i in range(len(y_raw))]
    prev = [(np.asarray(x_raw[i, PREV_FIRE_IDX]) == 1) for i in range(len(y_raw))]
    new = np.array([int((y & ~p).sum()) for y, p in zip(ys, prev, strict=True)])
    if kind == "hard":
        order = np.argsort(-new, kind="stable")
    else:
        candidates = (new > 0) & np.array([p.any() for p in prev], dtype=bool)
        if not candidates.any():
            return []
        median = np.median(new[candidates])
        order = np.argsort(np.where(candidates, np.abs(new - median), np.inf), kind="stable")
        order = order[candidates[order]]
    chosen: list[int] = []
    for i in order:
        if len(chosen) == n or new[i] == 0:
            break
        if all(_max_shifted_iou(ys[i], ys[j]) <= max_overlap for j in chosen):
            chosen.append(int(i))
    return chosen


def _max_shifted_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Largest IoU of two masks over every relative shift (overlapping NDWS patches of
    one fire are offset by an arbitrary number of pixels). The intersection at every
    shift is the cross-correlation of the masks (FFT, zero padding: no wrap-around); the
    union counts every pixel of both masks, also those shifted out of the overlap."""
    n_a, n_b = int(a.sum()), int(b.sum())
    if n_a == 0 or n_b == 0:
        return 0.0
    h, w = a.shape
    shape = (2 * h, 2 * w)
    corr = np.fft.irfft2(np.fft.rfft2(a.astype(float), shape)
                         * np.conj(np.fft.rfft2(b.astype(float), shape)), shape)
    inter = float(np.rint(corr.max()))
    return inter / (n_a + n_b - inter)


def figure_fields(run_dir: str | Path, out: str | Path | None = None, split: str = "test",
                  n: int = 4, indices: list[int] | None = None, device: str = "cpu",
                  overrides: dict | None = None, kind: str = "hard") -> Path:
    """For a few samples of ``split``: the input (fire masks and wind), R(x) and w(x) for
    a Huygens model (and s(x) with spontaneous ignition), and the predicted probability of
    the best checkpoint of ``run_dir``.
    The samples are ``indices``, or else ``n`` samples of ``kind`` (see ``pick_samples``),
    named in the title. ``overrides`` (nested) change the stored config, e.g. the data
    folder of a run trained on another machine (``evaluate.run_overrides``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from src.evaluate import build_split, load_checkpoint, model_from_checkpoint, run_overrides
    from src.train import merge

    ckpt = load_checkpoint(run_dir)
    cfg = merge(ckpt["config"], run_overrides(overrides or {}))
    dev = torch.device(device)
    model = model_from_checkpoint(ckpt, dev)
    dataset = build_split(cfg, split)
    x_raw, y_raw = _raw_split(cfg, split, dataset)
    if indices:
        indices, label = list(indices), "selected samples"
    else:
        indices, label = pick_samples(x_raw, y_raw, n, kind=kind), SAMPLE_KINDS[kind]

    x = torch.stack([dataset[i]["x"] for i in indices]).to(dev)
    huygens = hasattr(model, "physical_fields")
    with torch.no_grad():
        if huygens:
            fields = {k: v.float().cpu().numpy() for k, v in model.physical_fields(x).items()}
            prob = fields["m"][:, 0]
        else:
            prob = torch.sigmoid(model(x)).float().cpu().numpy()[:, 0]

    spot = huygens and "s" in fields
    ncols = 2 + huygens + spot
    fig, axes = plt.subplots(len(indices), ncols, figsize=(3.3 * ncols + 0.8,
                                                           3.2 * len(indices) + 0.9),
                             squeeze=False, layout="constrained")
    elev_idx = CHANNELS.index("elevation")
    r_max = float(np.percentile(fields["R"], 99.5)) if huygens else None
    im_r = im_s = im_p = None
    for row, i in enumerate(indices):
        xi, yi = np.asarray(x_raw[i]), np.asarray(y_raw[i])
        n_new = int(((yi == 1) & (xi[PREV_FIRE_IDX] != 1)).sum())
        ax = axes[row, 0]
        plot_wind_arrows(xi, yi, ax)
        ax.set_ylabel(f"sample {i}\n{n_new} new fire pixels", fontsize=8,
                      color=COLORS["text"])
        if huygens:
            im_r = plot_R_map(fields["R"][row, 0], fields["w"][row], xi[elev_idx],
                              axes[row, 1], vmax=r_max, prev=xi[PREV_FIRE_IDX])
        if spot:
            im_s = plot_spot_map(fields["s"][row, 0], xi[PREV_FIRE_IDX], yi, axes[row, 2])
        im_p = plot_probability(prob[row], xi[PREV_FIRE_IDX], yi, axes[row, -1])
    titles = ["input: fire and wind (u, v)"]
    if huygens:
        titles.append("learned R(x), w(x) (arrows), elevation")
    if spot:
        titles.append("learned spontaneous ignition s(x)")
    titles.append("predicted probability")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=9, color=COLORS["text"], loc="left")
    if huygens:
        fig.colorbar(im_r, ax=axes[:, 1], shrink=0.6, label="R (spread rate)")
    if spot:
        fig.colorbar(im_s, ax=axes[:, 2], shrink=0.6, label="s (log scale)")
    fig.colorbar(im_p, ax=axes[:, -1], shrink=0.6, label="P(fire on day J+1)")
    handles = legend_handles() + [
        Line2D([], [], color=COLORS["text"], linewidth=1, label="outline: fire on day J"),
        Line2D([], [], color=COLORS["fire_new"], linewidth=1.2,
               label="outline: fire on day J+1"),
    ]
    if huygens:
        handles.append(Line2D([], [], color=COLORS["text"], marker=r"$\rightarrow$",
                              linestyle="", markersize=10, label="learned w (u, v)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.5)
    fig.suptitle(f"{ckpt['run_name']} ({split} split, epoch {ckpt['epoch']})\n{label}",
                 fontsize=10, color=COLORS["text"])
    suffix = "" if kind == "hard" or label == "selected samples" else f"_{kind}"
    out = Path(out) if out else FIGURES / f"fields_{ckpt['run_name']}_{split}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Figures of the project (see module doc).")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("curves", help="metric against the fraction of training data")
    c.add_argument("--csv", default="results/metrics.csv")
    c.add_argument("--loss", default="bce-w3.0", help="keep this loss ('any': no filter)")
    c.add_argument("--split", default="val", help="keep this split ('any': no filter)")
    c.add_argument("--metrics", nargs="+", default=["auc_pr", "auc_pr_ignition"])
    c.add_argument("--out", default=None, help="default results/figures/data_curves_<split>.png")

    f = sub.add_parser("fields", help="R(x), w(x) and predictions of a trained run")
    f.add_argument("run", help="run folder (with best.pt)")
    f.add_argument("--split", choices=["test", "val"], default="test")
    f.add_argument("--n", type=int, default=4, help="number of samples")
    f.add_argument("--samples", choices=sorted(SAMPLE_KINDS), default="hard",
                   help="hard: most new fire pixels; typical: median number of new fire "
                        "pixels (ignored with --indices)")
    f.add_argument("--indices", type=int, nargs="+", default=None)
    f.add_argument("--device", default="cpu")
    f.add_argument("--out", default=None)
    f.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="change the run's config, e.g. data.dir=data/processed for a run "
                        "trained on another machine (keys of evaluate.py --override)")
    args = p.parse_args(argv)

    from src.train import _cli_path, parse_overrides, resolve_path

    if args.command == "curves":
        loss = None if args.loss == "any" else args.loss
        split = None if args.split == "any" else args.split
        out = args.out or FIGURES / f"data_curves_{args.split}.png"
        path = figure_data_curves(_cli_path(args.csv), resolve_path(out), loss, split,
                                  tuple(args.metrics))
    else:
        path = figure_fields(_cli_path(args.run), args.out and resolve_path(args.out),
                             args.split, args.n, args.indices, args.device,
                             parse_overrides(args.override), args.samples)
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
