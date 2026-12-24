"""Analysis of the main ablation (configs/ablation.yaml): models x fractions x seeds.

Reads the sweep state left by the Kaggle notebook (``<state>/metrics.csv`` and
``<state>/runs/``, default ``results/kaggle_train_ablation``) and:

* writes ``results/ablation.csv``: the 45 runs of the ablation, matched on their
  ``config.yaml`` with the rule of ``train.py --skip-done`` (other runs restored into the
  same state, e.g. the weight decay test, have the same columns and are left out), and
  the last row of each baseline of ``src.constants.BASELINES`` found in
  ``<state>/metrics.csv`` (persistence; position prior, run locally with
  ``python src/train.py --config configs/position.yaml --override out.dir=<state>/runs
  --override out.metrics_csv=<state>/metrics.csv``, it needs no GPU);
* prints, per model and fraction, mean ± std over the seeds of the validation metrics,
  the best epochs, and the paired difference to the U-Net (same fraction and seed: same
  training subset and initialization seed);
* writes ``results/figures/ablation_data_curves.png`` (``src/visualize.py``: AUC-PR and
  ignition AUC-PR against the fraction, gain over the U-Net) and
  ``results/figures/ablation_training_curves.png`` (validation AUC-PR per epoch, mean
  over the seeds, one panel per fraction).

Usage: ``python scripts/analyze_ablation.py [state folder]``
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
sys.path.insert(0, str(ROOT))

from src import kaggle_utils as ku  # noqa: E402
from src.constants import BASELINES  # noqa: E402
from src.train import CSV_COLUMNS  # noqa: E402
from src.visualize import (  # noqa: E402
    COLORS,
    DPI,
    FIGURES,
    SERIES,
    _style_axis,
    figure_data_curves,
)

STATE = ROOT / "results" / "kaggle_train_ablation"
CSV_OUT = ROOT / "results" / "ablation.csv"
ABLATION = ROOT / "configs" / "ablation.yaml"
MODELS = ["unet", "unet_d4", "equi", "unet_huygens", "equi_huygens"]
SERIES_OF = {"unet": ("unet", False), "unet_d4": ("unet", True), "equi": ("equi", False),
             "unet_huygens": ("unet_huygens", False),
             "equi_huygens": ("equi_huygens", False)}
METRICS = ["auc_pr", "f1", "auc_pr_ignition", "ece"]


def sweep_rows(state: Path) -> list[tuple[dict, dict]]:
    """``[(config, results row), ...]`` for the 45 runs of the ablation, in sweep order."""
    items = [f"out.dir={state / 'runs'}", f"out.metrics_csv={state / 'metrics.csv'}"]
    status = ku.ablation_status(ABLATION, items)
    missing = [cfg["name"] for cfg, row in status if row is None]
    if missing:
        raise RuntimeError(f"{len(missing)} runs of the ablation not finished: {missing}")
    return status


def write_csv(status: list[tuple[dict, dict]], state: Path) -> list[dict]:
    rows = [row for _, row in status]
    with open(state / "metrics.csv", newline="", encoding="utf-8") as f:
        state_rows = list(csv.DictReader(f))
    baselines = [[r for r in state_rows if r["model"] == m][-1:] for m in BASELINES]
    rows = [r for b in baselines for r in b] + rows
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_tables(status: list[tuple[dict, dict]]) -> None:
    by = {(cfg["name"], cfg["data"]["fraction"], cfg["seed"]): row for cfg, row in status}
    fractions = sorted({k[1] for k in by})
    seeds = sorted({k[2] for k in by})
    head = f"{'':14s}" + "".join(f"{100 * f:>16g} %" for f in fractions)
    for metric in METRICS:
        print(f"\n{metric} (validation, mean ± std over {len(seeds)} seeds)\n{head}")
        for m in MODELS:
            cells = []
            for f in fractions:
                v = np.array([float(by[(m, f, s)][metric]) for s in seeds])
                cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}")
            print(f"{m:14s}" + "".join(f"{c:>18s}" for c in cells))
    print(f"\nbest epoch per seed\n{head}")
    for m in MODELS:
        cells = [",".join(by[(m, f, s)]["best_epoch"] for s in seeds) for f in fractions]
        print(f"{m:14s}" + "".join(f"{c:>18s}" for c in cells))
    for ref, models in (("unet", MODELS[1:]), ("unet_huygens", ["equi_huygens"])):
        print(f"\nAUC-PR: paired difference to {ref} (mean; per seed)\n{head}")
        for m in models:
            cells = []
            for f in fractions:
                d = [float(by[(m, f, s)]["auc_pr"]) - float(by[(ref, f, s)]["auc_pr"])
                     for s in seeds]
                cells.append(f"{np.mean(d):+.3f} ({' '.join(f'{x:+.3f}' for x in d)})")
            print(f"{m:14s}" + "".join(f"{c:>30s}" for c in cells))


def figure_training_curves(status: list[tuple[dict, dict]], state: Path) -> Path:
    fractions = sorted({cfg["data"]["fraction"] for cfg, _ in status})
    fig, axes = plt.subplots(1, len(fractions), figsize=(5.2 * len(fractions), 4.4))
    for ax, f in zip(axes, fractions, strict=True):
        _style_axis(ax, f"{100 * f:g} % of the training data",
                    "validation AUC-PR, mean of the seeds; dot: mean best epoch")
        for m in MODELS:
            curves, best = [], []
            for cfg, row in status:
                if cfg["name"] == m and cfg["data"]["fraction"] == f:
                    path = state / "runs" / row["run_name"] / "history.csv"
                    with open(path, newline="", encoding="utf-8") as fh:
                        hist = list(csv.DictReader(fh))
                    curves.append([float(h["val_auc_pr"]) for h in hist])
                    best.append(int(row["best_epoch"]))
            n = min(len(c) for c in curves)
            mean = np.array([c[:n] for c in curves]).mean(0)
            label, color, marker = SERIES[SERIES_OF[m]]
            epochs = np.arange(1, n + 1)
            ax.plot(epochs, mean, color=color, linewidth=1.8, label=label)
            e = int(round(np.mean(best)))
            ax.scatter(e, mean[e - 1], s=48, color=color, marker=marker,
                       edgecolor="white", linewidth=1.0, zorder=3)
        ax.set_xlabel("epoch", fontsize=8, color=COLORS["text_2"])
        ax.set_xlim(1, n)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(MODELS), frameon=False,
               fontsize=8.5, labelcolor=COLORS["text"])
    fig.suptitle("Training curves of the ablation (validation)", x=0.01, ha="left",
                 fontsize=12, color=COLORS["text"], fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path = FIGURES / "ablation_training_curves.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def main(state: Path = STATE) -> None:
    status = sweep_rows(state)
    rows = write_csv(status, state)
    found = sorted({r["model"] for r in rows} & set(BASELINES))
    print(f"-> {CSV_OUT.relative_to(ROOT)} ({len(status)} runs + {', '.join(found)})")
    print_tables(status)
    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = [figure_data_curves(CSV_OUT, FIGURES / "ablation_data_curves.png"),
             figure_training_curves(status, state)]
    for path in paths:
        print(f"-> {Path(path).relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else STATE)
