"""Figure of the weight decay test (configs/weight_decay.yaml).

Reads ``<state>/metrics.csv`` and ``<state>/runs/<run_name>/{config.yaml,history.csv}``,
where ``<state>`` is the output folder of the Kaggle version (default
``results/kaggle_wd``), prints the table of the runs and writes
``results/figures/weight_decay_curves.png``: validation AUC-PR per epoch, one panel per
model, one line per weight decay, best epoch marked.

Usage: ``python scripts/plot_weight_decay.py [state folder]``
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_ablation_k import OUT, ROOT, TEXT, read_csv, style  # noqa: E402

STATE = ROOT / "results" / "kaggle_wd"
MODELS = ["unet", "unet_huygens"]
# Ordinal: one hue, light -> dark with the strength of the penalty.
COLOR = {1e-4: "#84b9f3", 1e-2: "#257de0", 1e-1: "#0f4a96"}


def load(state: Path) -> list[dict]:
    runs = []
    for r in read_csv(state / "metrics.csv"):
        if r["split"] != "val" or r["model"] not in MODELS:
            continue
        folder = state / "runs" / r["run_name"]
        cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        hist = read_csv(folder / "history.csv")
        runs.append({**r, "wd": float(cfg["train"]["weight_decay"]),
                     "curve": np.array([float(h["val_auc_pr"]) for h in hist])})
    return runs


def main(state: Path = STATE) -> None:
    runs = load(state)
    print(f"{'model':13s} {'weight decay':>12s} {'best AUC-PR':>11s} {'epoch':>5s} "
          f"{'F1':>6s} {'ignition':>8s} {'AUC-PR ep. 30':>13s}")
    for r in runs:
        print(f"{r['model']:13s} {r['wd']:>12.0e} {float(r['auc_pr']):>11.4f} "
              f"{r['best_epoch']:>5s} {float(r['f1']):>6.4f} "
              f"{float(r['auc_pr_ignition']):>8.4f} {r['curve'][-1]:>13.4f}")

    fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 3.8), sharey=True)
    for ax, model in zip(axes, MODELS, strict=True):
        style(ax)
        for r in sorted((r for r in runs if r["model"] == model), key=lambda r: r["wd"]):
            epochs = np.arange(1, len(r["curve"]) + 1)
            color = COLOR.get(r["wd"], TEXT)
            ax.plot(epochs, r["curve"], color=color, linewidth=2,
                    label=f"weight decay {r['wd']:.0e}")
            best = int(r["best_epoch"])
            ax.scatter(best, r["curve"][best - 1], s=60, color=color, edgecolor="white",
                       linewidth=1.5, zorder=3)
        ax.set_xlabel("epoch", color=TEXT)
        ax.set_title(f"{model}: validation AUC-PR (dot: best epoch)", fontsize=10,
                     color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Weight decay test: 100 % of the data, seed 0", fontsize=11, color=TEXT)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "weight_decay_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else STATE)
