"""Figures of the poster, drawn at their printed size in ``poster/figures/`` (PDF).

* ``data_curves.pdf``: test AUC-PR against the fraction of training data. The rows of
  ``--low-data`` (test metrics of configs/ablation_low_data.yaml, written by
  src/evaluate.py) are added to the curves when the file exists.
* ``overfitting.pdf``: validation AUC-PR per epoch at 5 % and 100 % of the data for the
  U-Net, with D4 augmentation, and for the equivariant U-Net.
* ``reach.pdf``: test AUC-PR within and beyond the reach of the propagation
  (``results/huygens_gap_test.csv``, ``results/huygens_spot_components_test.csv``).
* ``fields.pdf``: one test sample, spread rate R of the Huygens model without and with
  spontaneous ignition (same color scale), ignition field s and prediction.
* ``header.pdf``: one test sample (fire and wind) on the red of the title band.
* ``d4_views.pdf``: the 8 D4 transforms of one test sample, wind vectors included.
  Both samples are chosen among the fires that spread downwind, which is the case for
  only half of them (``scripts/check_downwind.py``); the poster says so.

The poster has its own colors (red theme), set here: src/visualize.py is unchanged.

It also prints the numbers quoted in the poster (paired differences, overfitting).

Usage: ``python scripts/poster_figures.py [--only data_curves overfitting reach ...]``
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.visualize import (  # noqa: E402
    COLORS,
    plot_probability,
    plot_R_map,
    plot_spot_map,
    plot_wind_arrows,
)

RESULTS = ROOT / "results"
RUNS = RESULTS / "kaggle_2x2D4" / "runs"
RUNS_LOW = RESULTS / "kaggle_5" / "runs"
LOW_VAL = RESULTS / "ablation_low_data.csv"
OUT = ROOT / "poster" / "figures"
MM = 1 / 25.4
COLUMN_MM = 262  # width of a poster column

UNET, D4, EQUI = ("unet", False), ("unet", True), ("equi", False)
B, AB = ("unet_huygens", False), ("equi_huygens", False)
NAMES = {UNET: "U-Net", D4: "U-Net + D4 aug.", EQUI: "Equivariant (A)", B: "Huygens (B)",
         AB: "A + B"}
# Warm colors: symmetry; cold colors: Huygens propagation; gray: reference.
RED = "#8c1620"  # title band and section bars of poster.tex
STYLE = {UNET: ("#4a4a4a", "o"), D4: ("#b3202c", "s"), EQUI: ("#f0a33c", "D"),
         B: ("#1f5fa8", "^"), AB: ("#9a6bc4", "v")}
SPOT_COLOR = "#35a79c"
COLORS.update(fire_new="#d7301f", fire_today="#2b2b2b", wind="#6b7f93")
R_MAP = LinearSegmentedColormap.from_list("R", ["#fff5f0", "#f4a582", "#d7301f", "#67000d"])
P_MAP = LinearSegmentedColormap.from_list("P", ["#f6f8fb", "#a9c3de", "#3f77b0", "#12335c"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 20, "axes.labelsize": 20, "xtick.labelsize": 19, "ytick.labelsize": 19,
    "legend.fontsize": 19, "pdf.fonttype": 42, "axes.edgecolor": "#999999",
    "axes.labelcolor": COLORS["text"], "xtick.color": COLORS["text_2"],
    "ytick.color": COLORS["text_2"], "text.color": COLORS["text"],
})


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: dict) -> tuple:
    return row["model"], row["augment_d4"] == "True"


def clean(ax, grid: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=COLORS["grid"], linewidth=1.2)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    print(f"-> {OUT / name}.pdf")


def data_curves(low_data: Path) -> None:
    rows = read(RESULTS / "ablation_test.csv")
    if low_data.exists():
        rows += read(low_data)
    values: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if key(r) in NAMES:
            values[key(r)][float(r["fraction"])].append(float(r["auc_pr"]))
    fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, 108 * MM), layout="constrained")
    fractions = sorted({f for d in values.values() for f in d})
    for i, (k, name) in enumerate(NAMES.items()):
        color, marker = STYLE[k]
        f = np.array(sorted(values[k]))
        x = f * 1.035 ** (i - 2)
        ax.vlines(x, [min(values[k][v]) for v in f], [max(values[k][v]) for v in f],
                  color=color, linewidth=3, alpha=0.45)
        ax.plot(x, [np.mean(values[k][v]) for v in f], color=color, marker=marker,
                linewidth=3.5, markersize=13, markeredgecolor="white", markeredgewidth=1.5,
                label=name)
    ax.set_xscale("log")
    ax.set_xticks(fractions, [f"{100 * f:g} %" for f in fractions])
    ax.minorticks_off()
    ax.set_xlabel("fraction of the training data")
    ax.set_ylabel("test AUC-PR")
    clean(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=5,
               frameon=False, handlelength=1.1, handletextpad=0.35, columnspacing=0.8,
               fontsize=17)
    save(fig, "data_curves")


def paired_numbers(low_data: Path) -> None:
    for split, name, low in (("val", "ablation.csv", LOW_VAL),
                             ("test", "ablation_test.csv", low_data)):
        score = {(key(r), r["fraction"], r["seed"]): float(r["auc_pr"])
                 for r in read(RESULTS / name) + read(low)}
        for a, b in ((D4, UNET), (EQUI, UNET), (D4, EQUI)):
            d = np.array([[score[a, f, s] - score[b, f, s] for s in "012"]
                          for f in ("0.05", "0.1", "0.25", "1.0")])
            print(f"{split:4s} {NAMES[a]} - {NAMES[b]}: {d.mean():+.4f}, "
                  f"{(d > 0).sum()}/12 above 0; at 5, 10, 25, 100 %: "
                  + " ".join(f"{x:+.4f}" for x in d.mean(1)))


def histories(k: tuple, fraction: str) -> np.ndarray:
    """(seeds, epochs) validation AUC-PR of the runs of the main ablation, or of the
    low-data one at 5 %."""
    table, runs = (LOW_VAL, RUNS_LOW) if fraction == "0.05" else (RESULTS / "ablation.csv", RUNS)
    return np.array([[float(e["val_auc_pr"]) for e in read(runs / r["run_name"] / "history.csv")]
                     for r in read(table) if key(r) == k and r["fraction"] == fraction])


def overfitting() -> None:
    for fraction in ("0.05", "0.1", "0.25", "1.0"):
        for k in (UNET, EQUI, D4):
            h = histories(k, fraction)
            best, last = h.max(1).mean(), h[:, -5:].mean()
            print(f"fraction {fraction:4s} {NAMES[k]:16s} best {best:.3f}  last 5 epochs "
                  f"{last:.3f}  loss {best - last:.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_MM * MM, 104 * MM), sharey=True,
                             layout="constrained")
    for ax, fraction, title in zip(axes, ("0.05", "1.0"), ("5 % of the data", "100 %"),
                                   strict=True):
        for k in (UNET, D4, EQUI):
            color = STYLE[k][0]
            h = histories(k, fraction)
            epochs = np.arange(1, h.shape[1] + 1)
            ax.fill_between(epochs, h.min(0), h.max(0), color=color, alpha=0.2, linewidth=0)
            ax.plot(epochs, h.mean(0), color=color, linewidth=3, label=NAMES[k])
        ax.set_xlim(1, len(epochs))
        ax.set_ylim(0.12, 0.32)
        ax.set_title(title, loc="left", fontsize=20)
        ax.set_xlabel("epoch")
        clean(ax)
    axes[0].set_ylabel("validation AUC-PR")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               frameon=False, handlelength=1.6)
    save(fig, "overfitting")


def reach() -> None:
    zones: dict = defaultdict(lambda: ([], []))
    for r in read(RESULTS / "huygens_gap_test.csv"):
        for zone, column in zip(zones[r["model"]], ("auc_pr_near", "auc_pr_far"), strict=True):
            zone.append(float(r[column]))
    for r in read(RESULTS / "huygens_spot_components_test.csv"):
        if r["model"].endswith("+spot"):
            for zone, column in zip(zones[r["model"]], ("full_near", "full_far"), strict=True):
                zone.append(float(r[column]))
    order = [("unet", UNET), ("unet_d4", D4), ("equi", EQUI), ("unet_huygens", B),
             ("equi_huygens", AB), ("unet_huygens+spot", None)]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_MM * MM, 94 * MM), sharey=True, sharex=True,
                             layout="constrained")
    titles = ("within 16 px of the fire", "beyond 16 px")
    for ax, zone, title in zip(axes, (0, 1), titles, strict=True):
        for y, (label, k) in enumerate(order):
            v = zones[label][zone]
            ax.barh(y, np.mean(v), height=0.68, color=STYLE[k][0] if k else SPOT_COLOR)
            ax.plot(v, [y] * len(v), "o", color=COLORS["text"], markersize=5)
            ax.text(max(v) + 0.012, y, f"{np.mean(v):.3f}", va="center")
        ax.set_title(title, loc="left", fontsize=20)
        ax.set_xlim(0, 0.48)
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_xlabel("test AUC-PR")
        clean(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)), [NAMES[k] if k else "B + ignition s"
                                           for _, k in order], color=COLORS["text"])
    axes[0].invert_yaxis()
    save(fig, "reach")


def fields(sample: int, seed: str) -> None:
    import torch

    from src.dataset import NDWSDataset
    from src.evaluate import load_checkpoint, model_from_checkpoint

    data = ROOT / "data" / "processed"
    x = NDWSDataset(data, "test")[sample]["x"][None]
    x_raw = np.array(np.load(data / "test_x.npy", mmap_mode="r")[sample])
    y_raw = np.array(np.load(data / "test_y.npy", mmap_mode="r")[sample])
    out = {}
    for r in read(RESULTS / "ablation_huygens.csv"):
        if (r["fraction"], r["seed"], r["augment_d4"]) == ("1.0", seed, "False"):
            model = model_from_checkpoint(load_checkpoint(RUNS / r["run_name"]),
                                          torch.device("cpu"))
            out[r["spot_ignition"]] = {k: v[0].numpy() for k, v in
                                       model.physical_fields(x).items()}
    without, spot = out["False"], out["True"]
    prev, elevation = x_raw[PREV_FIRE_IDX], x_raw[CHANNELS.index("elevation")]
    fig, axes = plt.subplots(1, 5, figsize=(352 * MM, 101 * MM), layout="compressed")
    plot_wind_arrows(x_raw, y_raw, axes[0], step=10)
    vmax = float(np.percentile(without["R"], 99.5))
    for ax, f in zip(axes[1:3], (without, spot), strict=True):
        im_r = plot_R_map(f["R"][0], f["w"], elevation, ax, vmax=vmax, prev=prev, step=10,
                          px_per_unit=6)
    im_s = plot_spot_map(spot["s"][0], prev, y_raw, axes[3])
    im_p = plot_probability(spot["m"][0], prev, y_raw, axes[4])
    for ax in axes[1:3]:
        ax.images[0].set_cmap(R_MAP)
    for im in (im_s, im_p):
        im.set_cmap(P_MAP)
    for ax, title in zip(axes, ("fire and wind", "R, model B", "R, B + ignition",
                                "s, B + ignition", "prediction"), strict=True):
        ax.set_title(title, loc="left", fontsize=19)
    for im, ax, label in ((im_r, axes[1:3], "R (same scale)"), (im_s, axes[3], "s (log scale)"),
                          (im_p, axes[4], "P(fire)")):
        fig.colorbar(im, ax=ax, location="bottom", shrink=0.8, aspect=30, label=label)
    save(fig, "fields")


def raw_sample(sample: int) -> tuple[np.ndarray, np.ndarray]:
    data = ROOT / "data" / "processed"
    return tuple(np.array(np.load(data / f"test_{a}.npy", mmap_mode="r")[sample]) for a in "xy")


def header(sample: int) -> None:
    x, y = raw_sample(sample)
    img = np.empty(y.shape + (3,))
    img[:] = matplotlib.colors.to_rgb(RED)
    img[(y == 1) & (x[PREV_FIRE_IDX] != 1)] = matplotlib.colors.to_rgb("#f0a33c")
    img[x[PREV_FIRE_IDX] == 1] = 1.0
    fig = plt.figure(figsize=(76 * MM, 76 * MM), facecolor=RED)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(img, interpolation="nearest")
    rows, cols = np.mgrid[4:64:8, 4:64:8]
    u, v = x[VECTOR_IDX[0]][rows, cols], x[VECTOR_IDX[1]][rows, cols]
    ax.quiver(cols, rows, u, -v, angles="xy", scale_units="xy", scale=1 / 1.4,
              color="#e3b1b1", width=0.009, headwidth=3.5, headlength=4, headaxislength=3.5)
    ax.axis("off")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "header.pdf", facecolor=RED)
    plt.close(fig)
    print(f"-> {OUT / 'header'}.pdf")


def d4_views(sample: int) -> None:
    import torch

    from src import d4

    x, y = (torch.from_numpy(a).float() for a in raw_sample(sample))
    x, y = x[:, 14:50, 14:50], y[14:50, 14:50]  # central 36 x 36 pixels
    fig, axes = plt.subplots(1, 8, figsize=(COLUMN_MM * MM, 33 * MM), layout="constrained")
    for g, ax in enumerate(axes):
        gx = d4.apply_d4(x[None], g)[0].numpy()
        gy = d4.transform_spatial(y[None, None], g)[0, 0].numpy()
        plot_wind_arrows(gx, gy, ax, step=9, px_per_ms=1.6)
    save(fig, "d4_views")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    names = ["data_curves", "overfitting", "reach", "fields", "header", "d4_views"]
    p.add_argument("--only", nargs="+", choices=names, default=names)
    p.add_argument("--low-data", type=Path, default=RESULTS / "ablation_low_data_test.csv")
    p.add_argument("--sample", type=int, default=1199, help="test sample of fields.pdf")
    p.add_argument("--header-sample", type=int, default=1197, help="test sample of header.pdf")
    p.add_argument("--d4-sample", type=int, default=1131, help="test sample of d4_views.pdf")
    p.add_argument("--seed", default="0", help="seed of the Huygens runs of fields.pdf")
    args = p.parse_args()
    if "data_curves" in args.only:
        data_curves(args.low_data)
        paired_numbers(args.low_data)
    if "overfitting" in args.only:
        overfitting()
    if "reach" in args.only:
        reach()
    if "fields" in args.only:
        fields(args.sample, args.seed)
    if "header" in args.only:
        header(args.header_sample)
    if "d4_views" in args.only:
        d4_views(args.d4_sample)


if __name__ == "__main__":
    main()
