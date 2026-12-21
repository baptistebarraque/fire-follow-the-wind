"""Figures of the loss comparison (configs/loss_comparison.yaml).

Reads ``results/loss_comparison.csv`` (one line per run, validation split) and the
``runs/<run_name>/history.csv`` of each run, and writes up to four figures to
``results/figures/``:

* ``loss_comparison_metrics.png``: every metric per loss, one point per seed, mean as a
  tick. Top row: ranking metrics (higher is better). Bottom row: calibration.
* ``loss_comparison_paired.png``: difference to the reference loss (BCE, pos_weight=3)
  per seed, for the AUC-PR and the ignition AUC-PR (the seed effect cancels out).
* ``loss_comparison_vs_persistence.png``: the losses against the persistence baseline
  (``model == persistence`` line of the CSV), on a scale starting at 0.
* ``loss_comparison_curves.png``: validation AUC-PR per epoch, mean over seeds with the
  min-max band, one panel per loss family.

Usage: ``python scripts/plot_loss_comparison.py``
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "loss_comparison.csv"
OUT = ROOT / "results" / "figures"

# Loss variants in display order, with their short label and family.
LOSSES = [
    ("bce-w1.0", "w=1", "bce"),
    ("bce-w3.0", "w=3", "bce"),
    ("bce-w10.0", "w=10", "bce"),
    ("focal-g2.0-a0.25-nvalid", "α=0.25", "focal"),
    ("focal-g2.0-a0.5-nvalid", "α=0.5", "focal"),
    ("focal-g2.0-a0.75-nvalid", "α=0.75", "focal"),
]
REFERENCE = "bce-w3.0"
X = np.array([0.0, 1.0, 2.0, 3.6, 4.6, 5.6])  # gap between the two families

# Colours: one hue per family; within a family, an ordinal ramp (light -> dark) follows
# the strength of the positive-class weighting (pos_weight, alpha).
FAMILY = {"bce": "#257de0", "focal": "#f47230"}
RAMP = {
    "bce": ["#84b9f3", "#257de0", "#0f4a96"],
    "focal": ["#f59a6a", "#e0601f", "#9c3c0c"],
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}


def load_rows() -> list[dict]:
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def values(rows: list[dict], loss: str, key: str) -> np.ndarray:
    """Values of ``key`` for ``loss``, ordered by seed."""
    sel = sorted((r for r in rows if r["loss"] == loss), key=lambda r: int(r["seed"]))
    return np.array([float(r[key]) for r in sel])


def seeds(rows: list[dict], loss: str) -> list[int]:
    return sorted(int(r["seed"]) for r in rows if r["loss"] == loss)


def history(rows: list[dict], loss: str, key: str) -> np.ndarray:
    """``key`` per epoch for every seed of ``loss``: array (n_seeds, n_epochs)."""
    out = []
    for r in sorted((r for r in rows if r["loss"] == loss), key=lambda r: int(r["seed"])):
        with open(ROOT / "runs" / r["run_name"] / "history.csv", newline="") as f:
            out.append([float(h[key]) for h in csv.DictReader(f)])
    return np.array(out)


def style_axis(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold", pad=14)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=TEXT_2,
                va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def loss_xaxis(ax) -> None:
    ax.set_xticks(X, [lab for _, lab, _ in LOSSES])
    ax.set_xlim(X[0] - 0.6, X[-1] + 0.6)
    trans = ax.get_xaxis_transform()
    for xs, name in ((X[:3], "BCE (pos_weight)"), (X[3:], "focal, γ=2 (alpha)")):
        ax.text(xs.mean(), -0.17, name, transform=trans, ha="center", va="top",
                fontsize=8, color=TEXT_2)


def dot_panel(ax, rows, key: str, title: str, subtitle: str, fmt: str = "{:.3f}") -> None:
    """One point per seed, a tick at the mean, the mean written above."""
    style_axis(ax, title, subtitle)
    for x, (loss, _, fam) in zip(X, LOSSES, strict=True):
        v = values(rows, loss, key)
        for dx, s, y in zip((-0.12, 0.0, 0.12), seeds(rows, loss), v, strict=True):
            ax.scatter(x + dx, y, s=26, marker=SEED_MARKERS[s], color=FAMILY[fam],
                       edgecolor="white", linewidth=0.8, zorder=3, alpha=0.9)
        ax.hlines(v.mean(), x - 0.3, x + 0.3, color=TEXT, linewidth=2, zorder=4)
    lo, hi = ax.get_ylim()
    for x, (loss, _, _) in zip(X, LOSSES, strict=True):
        v = values(rows, loss, key)
        ax.text(x, v.max() + 0.04 * (hi - lo), fmt.format(v.mean()), ha="center",
                va="bottom", fontsize=7, color=TEXT)
    ax.set_ylim(lo, hi + 0.1 * (hi - lo))
    loss_xaxis(ax)


def baseline_line(ax, value: float | None, fmt: str = "{:.3f}", side: str = "right") -> None:
    """Persistence as a dotted line when it is near the U-Net values (the axis is
    extended to show it), else as a note at the edge of the panel."""
    if value is None:
        return
    lo, hi = ax.get_ylim()
    span = hi - lo
    if lo - span <= value <= hi + span:
        ax.set_ylim(min(lo, value - 0.05 * span), max(hi, value + 0.08 * span))
        ax.axhline(value, color=TEXT, linestyle=":", linewidth=1.4, zorder=2)
        x, ha = (X[-1] + 0.55, "right") if side == "right" else (X[0] - 0.55, "left")
        ax.text(x, value, f"persistence {fmt.format(value)}", ha=ha, va="bottom",
                fontsize=7.5, color=TEXT)
    else:
        below = value < lo
        # Free a strip at the edge for the note, so that it never covers a point.
        ax.set_ylim(lo - 0.12 * span, hi) if below else ax.set_ylim(lo, hi + 0.12 * span)
        ax.text(0.01, 0.02 if below else 0.98,
                f"persistence {fmt.format(value)} ({'below' if below else 'above'} the axis)",
                transform=ax.transAxes, ha="left", va="bottom" if below else "top",
                fontsize=7.5, color=TEXT)


def figure_metrics(rows, base: dict | None) -> Path:
    def ref(key: str) -> float | None:
        return float(base[key]) if base else None

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    top = [
        ("auc_pr", "AUC-PR", "all valid pixels: selection criterion"),
        ("auc_pr_ignition", "AUC-PR ignition", "pixels not burning on day J"),
        ("auc_pr_changed", "AUC-PR changed", "ignitions vs extinctions"),
        ("f1", "F1", "threshold tuned on validation"),
    ]
    for ax, (key, title, sub) in zip(axes[0], top, strict=True):
        dot_panel(ax, rows, key, title, sub + "  ·  higher is better")
        baseline_line(ax, ref(key))

    dot_panel(axes[1, 0], rows, "brier", "Brier score", "lower is better", "{:.4f}")
    baseline_line(axes[1, 0], ref("brier"), "{:.4f}", side="left")
    dot_panel(axes[1, 1], rows, "ece", "ECE (10 bins)", "lower is better", "{:.3f}")
    baseline_line(axes[1, 1], ref("ece"))

    ax = axes[1, 2]
    dot_panel(ax, rows, "mean_prob", "Mean predicted probability",
              "calibration in the large: should equal the fire rate", "{:.3f}")
    rate = float(rows[0]["fire_rate"])
    if base:  # a dotted line would sit on the fire rate: a mark in the gap instead
        ax.scatter(2.45, float(base["mean_prob"]), marker="D", s=30, color=TEXT,
                   zorder=5)
        ax.text(2.6, float(base["mean_prob"]),
                f"persistence {float(base['mean_prob']):.4f}", fontsize=7.5, color=TEXT,
                va="center")
        ax.set_ylim(0, ax.get_ylim()[1])
    ax.axhline(rate, color=TEXT_2, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(X[-1] + 0.55, rate, f"fire rate {rate:.4f}", ha="right", va="bottom",
            fontsize=7.5, color=TEXT_2)

    ax = axes[1, 3]
    dot_panel(ax, rows, "threshold", "F1-optimal threshold",
              "hollow: w=1 threshold + log(w) in logit", "{:.2f}")
    # A pos_weight w shifts the optimal logit by log(w): predicted threshold for w = 3, 10.
    t1 = values(rows, "bce-w1.0", "threshold").mean()
    logit1 = math.log(t1 / (1 - t1))
    for x, w in ((X[1], 3.0), (X[2], 10.0)):
        t = 1 / (1 + math.exp(-(logit1 + math.log(w))))
        ax.scatter(x + 0.38, t, s=60, facecolor="none", edgecolor=TEXT, linewidth=1.3,
                   zorder=5)

    # Seed legend (shape), shared.
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=TEXT_2, markersize=6,
                          label=f"seed {s}") for s, m in SEED_MARKERS.items()]
    handles.append(plt.Line2D([], [], color=TEXT, linewidth=2, label="mean of 3 seeds"))
    if base:
        handles.append(plt.Line2D([], [], color=TEXT, linewidth=1.4, linestyle=":",
                                  label="persistence baseline"))
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False, fontsize=8.5,
               labelcolor=TEXT, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Loss comparison: U-Net, 25 % of the training data, 30 epochs, validation "
                 "split", x=0.01, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
    path = OUT / "loss_comparison_metrics.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def paired_t(d: np.ndarray) -> tuple[float, float]:
    """Paired t statistic and two-sided p-value. Exact closed form for 2 degrees of
    freedom (3 seeds): P(|T| > t) = 1 - t / sqrt(t^2 + 2)."""
    n = d.size
    sd = d.std(ddof=1)
    if sd == 0:
        return math.inf, 0.0
    t = d.mean() / (sd / math.sqrt(n))
    if n != 3:
        return t, float("nan")
    return t, 1 - abs(t) / math.sqrt(t * t + 2)


def figure_paired(rows) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    others = [spec for spec in LOSSES if spec[0] != REFERENCE]
    xs = np.arange(len(others), dtype=float)
    xs[2:] += 0.6
    for ax, key, title in ((axes[0], "auc_pr", "AUC-PR"),
                           (axes[1], "auc_pr_ignition", "AUC-PR ignition")):
        style_axis(ax, f"{title}: difference to BCE w=3, same seed",
                   "the seed effect cancels out  ·  above 0: better than the reference")
        ref = values(rows, REFERENCE, key)
        ax.axhline(0, color=TEXT_2, linewidth=1.2, zorder=2)
        for x, (loss, _, fam) in zip(xs, others, strict=True):
            d = values(rows, loss, key) - ref
            for dx, s, y in zip((-0.1, 0.0, 0.1), seeds(rows, loss), d, strict=True):
                ax.scatter(x + dx, y, s=34, marker=SEED_MARKERS[s], color=FAMILY[fam],
                           edgecolor="white", linewidth=0.8, zorder=3)
            ax.hlines(d.mean(), x - 0.28, x + 0.28, color=TEXT, linewidth=2, zorder=4)
            _, p = paired_t(d)
            ax.text(x, max(d.max(), 0) + 0.0012, f"{d.mean():+.4f}\np = {p:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(xs, [lab for _, lab, _ in others])
        trans = ax.get_xaxis_transform()
        ax.text(xs[:2].mean(), -0.13, "BCE (pos_weight)", transform=trans, ha="center",
                va="top", fontsize=8, color=TEXT_2)
        ax.text(xs[2:].mean(), -0.13, "focal, γ=2 (alpha)", transform=trans, ha="center",
                va="top", fontsize=8, color=TEXT_2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=TEXT_2, markersize=6,
                          label=f"seed {s}") for s, m in SEED_MARKERS.items()]
    handles.append(plt.Line2D([], [], color=TEXT, linewidth=2, label="mean difference"))
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=8.5,
               labelcolor=TEXT)
    fig.text(0.01, 0.01, "p: paired t-test over 3 seeds (2 degrees of freedom), "
             "two-sided, not corrected for the 5 comparisons.", fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    path = OUT / "loss_comparison_paired.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def figure_curves(rows) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey="row")
    for col, (fam, fam_name) in enumerate((("bce", "BCE (pos_weight)"),
                                           ("focal", "focal, γ=2 (alpha)"))):
        members = [spec for spec in LOSSES if spec[2] == fam]
        for row, (key, name) in enumerate((("val_auc_pr", "validation AUC-PR"),
                                           ("val_ignition_auc_pr", "validation ignition "
                                                                   "AUC-PR"))):
            ax = axes[row, col]
            style_axis(ax, f"{fam_name}: {name}", "mean of 3 seeds, band: min-max")
            for (loss, lab, _), colour in zip(members, RAMP[fam], strict=True):
                h = history(rows, loss, key)
                ep = np.arange(1, h.shape[1] + 1)
                ax.fill_between(ep, h.min(0), h.max(0), color=colour, alpha=0.15,
                                linewidth=0)
                ax.plot(ep, h.mean(0), color=colour, linewidth=2, label=lab)
            ax.set_xlim(1, ep[-1] + 0.5)
            ax.set_xlabel("epoch", fontsize=8, color=TEXT_2)
            ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    axes[0, 0].set_ylim(0.15, 0.31)
    axes[1, 0].set_ylim(0.10, 0.27)
    fig.tight_layout(h_pad=2.5)
    path = OUT / "loss_comparison_curves.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def figure_vs_persistence(rows, base: dict) -> Path:
    """The six losses against the persistence baseline, on a scale starting at 0."""
    rate = float(rows[0]["fire_rate"])
    panels = [
        ("auc_pr", "AUC-PR", f"random level = fire rate ({rate:.4f})", rate),
        ("auc_pr_ignition", "AUC-PR ignition",
         "persistence = random level (ignition rate)", None),
        ("f1", "F1", "threshold tuned on validation", None),
        ("auc_pr_changed", "AUC-PR changed",
         "persistence = random level (share of ignitions)", None),
    ]
    xs = np.concatenate([[-1.4], X])
    labels = ["persistence"] + [lab for _, lab, _ in LOSSES]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.9))
    for ax, (key, title, sub, floor) in zip(axes, panels, strict=True):
        style_axis(ax, title, sub)
        b = float(base[key])
        ax.bar(xs[0], b, width=0.7, color="#9c9c9c", zorder=2)
        ax.text(xs[0], b, f"{b:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        for x, (loss, _, fam) in zip(X, LOSSES, strict=True):
            v = values(rows, loss, key)
            ax.bar(x, v.mean(), width=0.7, color=FAMILY[fam], alpha=0.35, zorder=2)
            for dx, s, y in zip((-0.15, 0.0, 0.15), seeds(rows, loss), v, strict=True):
                ax.scatter(x + dx, y, s=16, marker=SEED_MARKERS[s], color=FAMILY[fam],
                           edgecolor="white", linewidth=0.6, zorder=3)
            ax.text(x, v.max(), f"{v.mean():.3f}", ha="center", va="bottom", fontsize=7,
                    color=TEXT)
            if key != "auc_pr_changed":
                ax.text(x, v.mean() / 2, f"×{v.mean() / b:.1f}", ha="center",
                        va="center", fontsize=7, color=TEXT, rotation=90)
        if floor is not None:
            ax.axhline(floor, color=TEXT_2, linestyle="--", linewidth=1.1, zorder=4)
        ax.set_xticks(xs, labels, rotation=30, ha="right")
        ax.set_xlim(xs[0] - 0.6, X[-1] + 0.6)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    fig.suptitle("U-Net (6 losses) against the persistence baseline (tomorrow's fire = "
                 "today's fire), validation split", x=0.01, ha="left", fontsize=12.5,
                 color=TEXT, fontweight="bold")
    fig.text(0.01, 0.01, "×: ratio to persistence.  Bars: mean of 3 seeds; points: seeds.  "
             "On the changed pixels, the burning pixels of day J are exactly the "
             "extinctions: a model that uses the day-J fire is pushed below the random "
             "level.", fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    path = OUT / "loss_comparison_vs_persistence.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def print_table(rows) -> None:
    keys = ["auc_pr", "auc_pr_ignition", "auc_pr_changed", "f1", "brier", "ece",
            "mean_prob", "threshold", "best_epoch"]
    print("loss".ljust(26) + "".join(k.rjust(17) for k in keys))
    for loss, _, _ in LOSSES:
        cells = []
        for k in keys:
            v = values(rows, loss, k)
            cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}".rjust(17))
        print(loss.ljust(26) + "".join(cells))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = [r for r in load_rows() if r["split"] == "val"]
    rows = [r for r in all_rows if r["model"] == "unet"]
    # Persistence is deterministic: one run, whatever its seed (the last one if several).
    bases = [r for r in all_rows if r["model"] == "persistence"]
    base = bases[-1] if bases else None
    print_table(rows)
    paths = [figure_metrics(rows, base), figure_paired(rows), figure_curves(rows)]
    if base:
        paths.append(figure_vs_persistence(rows, base))
    for path in paths:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
