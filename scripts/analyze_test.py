"""Test results of the main ablation (``MODE = "evaluate"`` of the Kaggle notebook).

Reads ``<eval>/test_metrics.csv`` and ``<eval>/equivariance.csv`` (default
``results/kaggle_evaluation``) and keeps the runs of ``results/ablation.csv`` (the 45 runs
of configs/ablation.yaml and the baselines, written by ``scripts/analyze_ablation.py``; the
position prior is evaluated locally, ``python src/evaluate.py <state>/runs/position_*
--out <eval>/test_metrics.csv --override data.dir=data/processed``):
the other runs evaluated in the same state (weight decay test) are left out. Then:

* writes ``results/ablation_test.csv`` (test metrics, threshold tuned on validation) and
  ``results/ablation_equivariance.csv``;
* prints, per model and fraction, mean ± std over the seeds of the test metrics, the paired
  difference to the U-Net (same fraction and seed) on validation and on test, and the
  equivariance gaps;
* prints paired tests of the AUC-PR differences over the 9 (fraction, seed) pairs (bootstrap
  interval, sign count, t-test and Wilcoxon if scipy is installed);
* writes ``results/figures/ablation_data_curves_test.png`` (as the validation figure),
  ``results/figures/ablation_equivariance.png`` (mean and maximum gap per model, log scale)
  and ``results/figures/ablation_paired_test.png`` (paired differences per comparison).

Usage: ``python scripts/analyze_test.py [eval folder]``
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import BASELINES  # noqa: E402
from src.visualize import COLORS, DPI, FIGURES, SERIES, _style_axis, figure_data_curves  # noqa: E402

EVAL = ROOT / "results" / "kaggle_evaluation"
VAL_CSV = ROOT / "results" / "ablation.csv"
TEST_CSV = ROOT / "results" / "ablation_test.csv"
EQ_CSV = ROOT / "results" / "ablation_equivariance.csv"
MODELS = ["unet", "unet_d4", "equi", "unet_huygens", "equi_huygens"]
SERIES_OF = {"unet": ("unet", False), "unet_d4": ("unet", True), "equi": ("equi", False),
             "unet_huygens": ("unet_huygens", False),
             "equi_huygens": ("equi_huygens", False)}
METRICS = ["auc_pr", "f1", "auc_pr_ignition", "ece"]


def read(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def name(row: dict) -> str:
    return "unet_d4" if row["augment_d4"] == "True" else row["model"]


def keep(rows: list[dict], names: set[str]) -> list[dict]:
    """Rows of the ablation runs, the last one per run (a run evaluated twice)."""
    last = {r["run_name"]: r for r in rows if r["run_name"] in names}
    missing = names - set(last)
    if missing:
        raise RuntimeError(f"{len(missing)} runs of the ablation not evaluated: "
                           f"{sorted(missing)}")
    return list(last.values())


def table(rows: list[dict]) -> dict:
    """``{(model, fraction): {seed: row}}`` without the baselines."""
    out: dict = defaultdict(dict)
    for r in rows:
        if r["model"] not in BASELINES:
            out[(name(r), float(r["fraction"]))][r["seed"]] = r
    return out


def print_tables(val: dict, test: dict, baselines: list[dict]) -> None:
    fractions = sorted({f for _, f in test})
    head = f"{'':14s}" + "".join(f"{100 * f:>16g} %" for f in fractions)
    for metric in METRICS:
        print(f"\n{metric} (test, mean ± std over the seeds)\n{head}")
        for m in MODELS:
            cells = []
            for f in fractions:
                v = np.array([float(r[metric]) for r in test[(m, f)].values()])
                cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}")
            print(f"{m:14s}" + "".join(f"{c:>18s}" for c in cells))
        for b in baselines:
            print(f"{b['model']:14s}{float(b[metric]):>18.4f}")
    for ref, models in (("unet", MODELS[1:]), ("unet_huygens", ["equi_huygens"])):
        for split, t in (("validation", val), ("test", test)):
            print(f"\nAUC-PR, {split}: paired difference to {ref} (mean; per seed)\n{head}")
            for m in models:
                cells = []
                for f in fractions:
                    d = [float(t[(m, f)][s]["auc_pr"]) - float(t[(ref, f)][s]["auc_pr"])
                         for s in sorted(t[(m, f)])]
                    cells.append(f"{np.mean(d):+.3f} ({' '.join(f'{x:+.3f}' for x in d)})")
                print(f"{m:14s}" + "".join(f"{c:>30s}" for c in cells))
    print(f"\nAUC-PR: test - validation (mean over the seeds)\n{head}")
    for m in MODELS:
        cells = [np.mean([float(test[(m, f)][s]["auc_pr"]) - float(val[(m, f)][s]["auc_pr"])
                          for s in test[(m, f)]]) for f in fractions]
        print(f"{m:14s}" + "".join(f"{c:>+18.3f}" for c in cells))


def figure_equivariance(rows: list[dict]) -> Path:
    """Mean and maximum equivariance gap per model (every run, log scale)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, key, title in ((axes[0], "mean_gap", "mean gap over pixels and elements"),
                           (axes[1], "max_gap", "maximum gap")):
        _style_axis(ax, title, "|p(g·x) - g·p(x)| on probabilities, test split, every run")
        for i, m in enumerate(MODELS):
            label, color, marker = SERIES[SERIES_OF[m]]
            v = [float(r[key]) for r in rows if r["model"] not in BASELINES and name(r) == m]
            jitter = np.linspace(-0.15, 0.15, len(v))
            ax.scatter(np.full(len(v), i) + jitter, v, s=30, color=color, marker=marker,
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_xscale("linear")
        ax.set_yscale("log")
        ax.set_xticks(range(len(MODELS)), [SERIES[SERIES_OF[m]][0] for m in MODELS],
                      rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("gap (log scale)", fontsize=8, color=COLORS["text_2"])
    fig.suptitle("D4 equivariance test: exact for A and A + B (float32 rounding)", x=0.01,
                 ha="left", fontsize=12, color=COLORS["text"], fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = FIGURES / "ablation_equivariance.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


# Paired comparisons of the significance figure: (model, reference).
COMPARISONS = [("unet_d4", "unet"), ("equi", "unet"), ("unet_huygens", "unet"),
               ("equi_huygens", "unet"), ("equi_huygens", "unet_huygens")]
FRACTION_COLORS = {0.1: "#84b9f3", 0.25: "#257de0", 1.0: "#0f4a96"}  # ordinal ramp
SEED_MARKERS = {"0": "o", "1": "s", "2": "^"}


def paired_differences(test: dict, model: str, ref: str) -> list[tuple[float, str, float]]:
    """``[(fraction, seed, AUC-PR of model - AUC-PR of ref), ...]`` on the test split."""
    return [(f, s, float(test[(model, f)][s]["auc_pr"]) - float(test[(ref, f)][s]["auc_pr"]))
            for f in sorted({f for _, f in test}) for s in sorted(test[(model, f)])]


def bootstrap_ci(d: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean of ``d``."""
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, d.size)).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def print_significance(test: dict) -> None:
    """Paired tests over the (fraction, seed) pairs: they are not independent (nested
    subsets, same seeds) and several comparisons are made: read the p-values as a guide."""
    try:
        from scipy import stats
    except ImportError:
        stats = None
    print("\nAUC-PR (test): paired difference over the 9 (fraction, seed) pairs")
    for model, ref in COMPARISONS:
        d = np.array([x for _, _, x in paired_differences(test, model, ref)])
        lo, hi = bootstrap_ci(d)
        line = (f"{model:13s} - {ref:12s} mean {d.mean():+.4f}  bootstrap 95 % "
                f"[{lo:+.4f}, {hi:+.4f}]  sign {(d > 0).sum()}+/{(d < 0).sum()}-")
        if stats is not None:
            line += (f"  t-test p={stats.ttest_1samp(d, 0).pvalue:.3f}  Wilcoxon "
                     f"p={stats.wilcoxon(d).pvalue:.3f}")
        print(line)


def figure_paired(test: dict) -> Path:
    """Paired test differences, one dot per (fraction, seed), mean and bootstrap 95 % CI."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    _style_axis(ax, "Test AUC-PR: paired difference to the reference model",
                "one dot per (fraction, seed): same training subset and seed; "
                "bar: mean and bootstrap 95 % interval")
    ax.axhline(0, color=COLORS["text_2"], linewidth=1.2, zorder=1)
    labels = []
    for i, (model, ref) in enumerate(COMPARISONS):
        pairs = paired_differences(test, model, ref)
        for j, (f, s, x) in enumerate(pairs):
            ax.scatter(i - 0.2 + 0.4 * j / (len(pairs) - 1), x, s=34,
                       color=FRACTION_COLORS.get(f, COLORS["text_2"]),
                       marker=SEED_MARKERS.get(s, "o"), edgecolor="white", linewidth=0.8,
                       zorder=3)
        d = np.array([x for _, _, x in pairs])
        lo, hi = bootstrap_ci(d)
        ax.vlines(i + 0.32, lo, hi, color=COLORS["text"], linewidth=2, zorder=2)
        ax.scatter(i + 0.32, d.mean(), s=40, color=COLORS["text"], zorder=3)
        ax.annotate(f"{d.mean():+.3f}", (i + 0.38, d.mean()), va="center", fontsize=8,
                    color=COLORS["text"])
        labels.append(f"{SERIES[SERIES_OF[model]][0]}\n− {SERIES[SERIES_OF[ref]][0]}")
    ax.set_xticks(range(len(COMPARISONS)), labels, fontsize=7.5)
    ax.set_xlim(-0.5, len(COMPARISONS) - 0.3)
    ax.set_ylabel("Δ AUC-PR (test)", fontsize=8, color=COLORS["text_2"])
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f"{100 * f:g} %")
               for f, c in FRACTION_COLORS.items()]
    handles += [plt.Line2D([], [], marker=m, linestyle="", color=COLORS["text_2"],
                           label=f"seed {s}") for s, m in SEED_MARKERS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, labelcolor=COLORS["text"])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = FIGURES / "ablation_paired_test.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def main(eval_dir: Path = EVAL) -> None:
    _, val_rows = read(VAL_CSV)
    names = {r["run_name"] for r in val_rows}
    columns, test_rows = read(eval_dir / "test_metrics.csv")
    test_rows = keep(test_rows, names)
    write(TEST_CSV, columns, test_rows)
    eq_columns, eq_rows = read(eval_dir / "equivariance.csv")
    eq_rows = keep(eq_rows, names)
    write(EQ_CSV, eq_columns, eq_rows)
    print(f"-> {TEST_CSV.relative_to(ROOT)}, {EQ_CSV.relative_to(ROOT)} "
          f"({len(test_rows)} runs)")

    baselines = [r for r in test_rows if r["model"] in BASELINES]
    test = table(test_rows)
    print_tables(table(val_rows), test, baselines)
    print_significance(test)
    print("\nequivariance gap (test): min..max over the runs")
    for m in MODELS + ["persistence"]:
        sel = [r for r in eq_rows if (r["model"] == m if m == "persistence" else
                                      r["model"] not in BASELINES and name(r) == m)]
        mean = [float(r["mean_gap"]) for r in sel]
        top = [float(r["max_gap"]) for r in sel]
        print(f"{m:14s} mean {min(mean):.1e}..{max(mean):.1e}   max {min(top):.1e}..{max(top):.1e}")

    FIGURES.mkdir(parents=True, exist_ok=True)
    for path in (figure_data_curves(TEST_CSV, FIGURES / "ablation_data_curves_test.png",
                                    split="test"),
                 figure_equivariance(eq_rows), figure_paired(test)):
        print(f"-> {Path(path).relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else EVAL)
