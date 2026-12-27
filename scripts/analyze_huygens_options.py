"""Analysis of configs/ablation_huygens.yaml: unet_huygens, spot_ignition x augment_d4.

2 x 2 design at 10, 25 and 100 % of the data, 3 seeds. The runs without either option
(reference) are those of the main ablation, read from ``results/ablation.csv``; the 27
others from the ``metrics.csv`` of the sweep state (default ``results/kaggle_2x2D4``), where
their columns identify them (``spot_ignition`` or ``augment_d4`` set, K = 16, extinction on:
no other run of the state has these options). This works without the run folders.

* writes ``results/ablation_huygens.csv``: the 36 runs (validation metrics);
* prints, per variant and fraction, mean ± std over the seeds of the validation metrics and
  the best epochs; the paired difference (same fraction and seed: same training subset and
  initialization seed) to the reference and to the U-Net of the main ablation; the
  interaction of the two options (does spot + D4 add up?);
* writes ``results/figures/ablation_huygens_data_curves.png``: AUC-PR and ignition AUC-PR
  against the fraction, the U-Net and the four variants (``src/visualize.py``).

Choice on the validation only. Usage:
``python scripts/analyze_huygens_options.py [state folder]``
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import BASELINES  # noqa: E402
from src.train import CSV_COLUMNS  # noqa: E402
from src.visualize import FIGURES, figure_data_curves  # noqa: E402

STATE = ROOT / "results" / "kaggle_2x2D4"
MAIN_CSV = ROOT / "results" / "ablation.csv"
CSV_OUT = ROOT / "results" / "ablation_huygens.csv"
# (spot_ignition, augment_d4) -> name
VARIANTS = {(False, False): "B (reference)", (True, False): "B + spot",
            (False, True): "B + D4", (True, True): "B + spot + D4"}
METRICS = ["auc_pr", "auc_pr_ignition", "f1", "ece"]


def variant(row: dict) -> tuple[bool, bool]:
    return row["spot_ignition"] == "True", row["augment_d4"] == "True"


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect(state: Path) -> tuple[list[dict], list[dict]]:
    """``(runs of the 2 x 2 design, rows of the main ablation)``."""
    main = read(MAIN_CSV)
    ref = [r for r in main if r["model"] == "unet_huygens"]
    new: dict[tuple, dict] = {}
    for r in read(state / "metrics.csv"):  # last row per run, as --skip-done
        if (r["model"] == "unet_huygens" and any(variant(r)) and r["K"] == "16"
                and r["extinction"] == "True" and r["loss"] == "bce-w3.0"):
            new[(r["fraction"], r["seed"], *variant(r))] = r
    if len(ref) != 9 or len(new) != 27:
        raise RuntimeError(f"expected 9 reference runs and 27 new ones, got {len(ref)} "
                           f"and {len(new)}: is the sweep finished?")
    return ref + list(new.values()), main


def table(rows: list[dict]) -> dict:
    """``{(variant, fraction): {seed: row}}``."""
    out: dict = {}
    for r in rows:
        out.setdefault((variant(r), float(r["fraction"])), {})[r["seed"]] = r
    return out


def print_tables(runs: list[dict], main: list[dict]) -> None:
    t = table(runs)
    unet = {(float(r["fraction"]), r["seed"]): r for r in main
            if r["model"] == "unet" and r["augment_d4"] == "False"}
    fractions = sorted({f for _, f in t})
    head = f"{'':16s}" + "".join(f"{100 * f:>16g} %" for f in fractions)
    for metric in METRICS:
        print(f"\n{metric} (validation, mean ± std over 3 seeds)\n{head}")
        for v, name in VARIANTS.items():
            cells = []
            for f in fractions:
                x = np.array([float(r[metric]) for r in t[(v, f)].values()])
                cells.append(f"{x.mean():.4f} ± {x.std(ddof=1):.4f}")
            print(f"{name:16s}" + "".join(f"{c:>18s}" for c in cells))
        cells = [f"{np.mean([float(unet[(f, s)][metric]) for s in '012']):.4f}"
                 for f in fractions]
        print(f"{'U-Net':16s}" + "".join(f"{c:>18s}" for c in cells))
    print(f"\nbest epoch per seed\n{head}")
    for v, name in VARIANTS.items():
        cells = [",".join(t[(v, f)][s]["best_epoch"] for s in "012") for f in fractions]
        print(f"{name:16s}" + "".join(f"{c:>18s}" for c in cells))

    def cell(d: list[float]) -> str:
        return f"{np.mean(d):+.3f} ({' '.join(f'{x:+.3f}' for x in d)})"

    def auc(v: tuple, f: float, s: str) -> float:
        return float(t[(v, f)][s]["auc_pr"])

    ref = (False, False)
    for ref_name in ("B (reference)", "U-Net"):
        print(f"\nAUC-PR: paired difference to {ref_name} (mean; per seed)\n{head}")
        for v, name in VARIANTS.items():
            if name == ref_name:
                continue
            cells = []
            for f in fractions:
                base = [auc(ref, f, s) if ref_name != "U-Net" else
                        float(unet[(f, s)]["auc_pr"]) for s in "012"]
                cells.append(cell([auc(v, f, s) - b for s, b in zip("012", base, strict=True)]))
            print(f"{name:16s}" + "".join(f"{c:>30s}" for c in cells))
    print(f"\nAUC-PR: interaction (spot + D4) - spot - D4 + reference (0: effects add up)"
          f"\n{head}")
    cells = [cell([auc((True, True), f, s) - auc((True, False), f, s)
                   - auc((False, True), f, s) + auc(ref, f, s) for s in "012"])
             for f in fractions]
    print(f"{'interaction':16s}" + "".join(f"{c:>30s}" for c in cells))


def main(state: Path = STATE) -> None:
    runs, main_rows = collect(state)
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    print(f"-> {CSV_OUT.relative_to(ROOT)} ({len(runs)} runs)")
    print_tables(runs, main_rows)

    # Figure: the U-Net of the main ablation, the four variants and the baselines.
    curves = ROOT / "results" / "ablation_huygens_curves.csv"
    keep = [r for r in main_rows if r["model"] in BASELINES
            or (r["model"] == "unet" and r["augment_d4"] == "False")] + runs
    try:
        with open(curves, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(keep)
        FIGURES.mkdir(parents=True, exist_ok=True)
        path = figure_data_curves(curves, FIGURES / "ablation_huygens_data_curves.png")
    finally:
        curves.unlink(missing_ok=True)
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else STATE)
