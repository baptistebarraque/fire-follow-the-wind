"""Figures of the ablation of the propagation range K (configs/ablation_k.yaml).

Reads ``<state>/metrics.csv`` (one line per run, validation split) and the
``<state>/runs/<run_name>/history.csv`` of each ``unet_huygens`` run, where ``<state>`` is
the output folder of the Kaggle version (default ``results/kaggle_ablation``), and writes
to ``results/figures/``:

* ``ablation_k_metrics.png``: validation AUC-PR, F1, ignition AUC-PR and best epoch per K,
  one point per seed, mean as a tick; the persistence baseline as a dashed line.
* ``ablation_k_curves.png``: validation AUC-PR and validation loss per epoch, mean over
  the seeds with the min-max band, one line per K.

Usage: ``python scripts/plot_ablation_k.py [state folder]``
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "results" / "kaggle_ablation"
OUT = ROOT / "results" / "figures"
MODEL = "unet_huygens"

# K is ordinal: one hue, light -> dark with the range (same ramp as plot_loss_comparison).
COLOR = {8: "#84b9f3", 16: "#257de0", 32: "#0f4a96"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}
METRICS = [
    ("auc_pr", "AUC-PR"),
    ("f1", "F1 (val-tuned threshold)"),
    ("auc_pr_ignition", "AUC-PR, new ignitions"),
    ("best_epoch", "best epoch (of 30)"),
]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metrics(runs: list[dict], persistence: dict | None, ks: list[int]) -> Path:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 3.6))
    for ax, (key, title) in zip(axes, METRICS, strict=True):
        style(ax)
        for i, k in enumerate(ks):
            rows = [r for r in runs if int(r["K"]) == k]
            values = [float(r[key]) for r in rows]
            for j, r in enumerate(rows):
                ax.scatter(i + (j - 1) * 0.08, float(r[key]), s=46, color=COLOR[k],
                           marker=SEED_MARKERS.get(int(r["seed"]), "o"),
                           edgecolor="white", linewidth=1.0, zorder=3)
            mean = float(np.mean(values))
            ax.hlines(mean, i - 0.22, i + 0.22, color=TEXT, linewidth=2, zorder=4)
            fmt = "{:.0f}" if key == "best_epoch" else "{:.3f}"
            ax.annotate(fmt.format(mean), (i + 0.26, mean), va="center", fontsize=9,
                        color=TEXT)
        if persistence is not None and key != "best_epoch":
            p = float(persistence[key])
            ax.axhline(p, color=TEXT_2, linestyle="--", linewidth=1)
            ax.annotate("persistence", (len(ks) - 0.5, p), va="bottom", ha="right",
                        fontsize=8, color=TEXT_2)
        ax.set_xticks(range(len(ks)), [f"K = {k}" for k in ks])
        ax.set_xlim(-0.5, len(ks) - 0.3)
        ax.set_title(title, fontsize=10, color=TEXT)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=TEXT_2, label=f"seed {s}")
               for s, m in SEED_MARKERS.items()]
    handles.append(plt.Line2D([], [], color=TEXT, linewidth=2, label="mean"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL}, 100 % of the data: propagation range K (validation)",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = OUT / "ablation_k_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_curves(runs: list[dict], state: Path, ks: list[int]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = [("val_auc_pr", "validation AUC-PR"),
              ("val_loss", "validation loss (levels differ with K: pixels out of reach)")]
    for ax, (key, title) in zip(axes, panels, strict=True):
        style(ax)
        for k in ks:
            curves = []
            for r in runs:
                if int(r["K"]) != k:
                    continue
                hist = read_csv(state / "runs" / r["run_name"] / "history.csv")
                curves.append([float(h[key]) for h in hist])
            n = min(len(c) for c in curves)
            arr = np.array([c[:n] for c in curves])
            epochs = np.arange(1, n + 1)
            ax.fill_between(epochs, arr.min(0), arr.max(0), color=COLOR[k], alpha=0.18,
                            linewidth=0)
            ax.plot(epochs, arr.mean(0), color=COLOR[k], linewidth=2, label=f"K = {k}")
            ax.annotate(f"K = {k}", (n + 0.4, arr.mean(0)[-1]), va="center", fontsize=9,
                        color=TEXT)
        ax.set_xlim(1, n + 4)
        ax.set_xlabel("epoch", color=TEXT)
        ax.set_title(title, fontsize=10, color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, loc="lower center")
    fig.suptitle(f"{MODEL}: mean over 3 seeds, band = min-max", fontsize=11, color=TEXT)
    fig.tight_layout()
    path = OUT / "ablation_k_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(state: Path = STATE) -> None:
    rows = [r for r in read_csv(state / "metrics.csv") if r["split"] == "val"]
    runs = [r for r in rows if r["model"] == MODEL]
    persistence = next((r for r in rows if r["model"] == "persistence"), None)
    ks = sorted({int(r["K"]) for r in runs})
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"{'K':>3} {'n':>2} {'AUC-PR':>15} {'F1':>15} {'ignition':>15} {'best ep.':>9}")
    for k in ks:
        sel = [r for r in runs if int(r["K"]) == k]

        def stat(key, sel=sel):
            v = np.array([float(r[key]) for r in sel])
            return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"

        epochs = ",".join(r["best_epoch"] for r in sel)
        print(f"{k:>3} {len(sel):>2} {stat('auc_pr'):>15} {stat('f1'):>15} "
              f"{stat('auc_pr_ignition'):>15} {epochs:>9}")
    for path in (plot_metrics(runs, persistence, ks), plot_curves(runs, state, ks)):
        print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else STATE)
