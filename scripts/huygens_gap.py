"""Where do the Huygens models lose against the U-Net? Reach decomposition of the AUC-PR.

The propagation moves the fire by at most one pixel (8-neighborhood) per step: after
K steps, a pixel farther than K pixels (Chebyshev distance) from the day-J fire cannot
burn (logit clamped at -30). This script splits the validation pixels into

* ``near``: within K pixels of the day-J fire (reachable by the propagation);
* ``far``: farther (out of reach),

and computes the AUC-PR of every model on each part, with the checkpoints of the main
ablation (``results/ablation.csv`` + the run folders of the sweep state). Comparing the
models on ``near`` tells whether the Huygens models are behind on what the physics can
model, or only on the fire it cannot reach.

Other runs (``--csv``, one or more results CSVs, and ``--state``, the sweep states holding
their folders), e.g. the options of unet_huygens (configs/ablation_huygens.yaml)::

    python scripts/huygens_gap.py --csv results/ablation.csv results/ablation_huygens.csv
        --state results/kaggle_train_ablation results/kaggle_2x2D4 --out <file>

Usage: ``python scripts/huygens_gap.py [--split val|test] [--fraction 1.0]
[--state results/kaggle_train_ablation]``
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import BASELINES  # noqa: E402
from src.evaluate import build_split, load_checkpoint, make_loader, model_from_checkpoint  # noqa: E402
from src.metrics import masked_auc_pr  # noqa: E402
from src.train import predict  # noqa: E402

MODELS = ["unet", "unet_d4", "equi", "unet_huygens", "equi_huygens"]


def run_label(row: dict) -> str:
    """``unet_d4`` for the U-Net with D4 augmentation; a Huygens model gets ``+spot`` and
    ``+d4`` for its options (``unet_huygens+spot+d4``)."""
    aug = row["augment_d4"] == "True"
    if row["model"] in ("unet_huygens", "equi_huygens"):
        return (row["model"] + ("+spot" if row["spot_ignition"] == "True" else "")
                + ("+d4" if aug else ""))
    return "unet_d4" if aug and row["model"] == "unet" else row["model"]


def run_dir(name: str, states: list[Path]) -> Path:
    for state in states:
        if (state / "runs" / name / "best.pt").exists():
            return state / "runs" / name
    raise FileNotFoundError(f"no folder of run {name} in {[str(s) for s in states]}")


def reach_mask(prev: torch.Tensor, k: int) -> torch.Tensor:
    """(N, H, W) bool: within ``k`` pixels (Chebyshev) of a day-J fire pixel."""
    fire = (prev > 0.5).float().unsqueeze(1)
    return F.max_pool2d(fire, 2 * k + 1, stride=1, padding=k)[:, 0] > 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--state", nargs="+", default=[str(ROOT / "results" / "kaggle_train_ablation")],
                   help="sweep states holding the run folders, searched in order")
    p.add_argument("--csv", nargs="+", default=[str(ROOT / "results" / "ablation.csv")],
                   help="results CSVs listing the runs (a run listed twice counts once)")
    p.add_argument("--data", default=str(ROOT / "data" / "processed"))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--out", default=None, help="default: results/huygens_gap[_test].csv")
    args = p.parse_args()
    args.out = Path(args.out).resolve() if args.out else ROOT / "results" / (
        "huygens_gap" + ("" if args.split == "val" else f"_{args.split}") + ".csv")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    listed: dict[str, dict] = {}
    for path in args.csv:
        with open(path, newline="", encoding="utf-8") as f:
            listed.update({r["run_name"]: r for r in csv.DictReader(f)
                           if r["model"] not in BASELINES
                           and float(r["fraction"]) == args.fraction})
    runs = list(listed.values())
    states = [Path(s) for s in args.state]
    device = torch.device("cpu")
    loader, near, rows = None, None, []
    for r in runs:
        name = run_label(r)
        ckpt = load_checkpoint(run_dir(r["run_name"], states))
        cfg = ckpt["config"]
        cfg["data"]["dir"] = args.data
        cfg["train"]["num_workers"] = 0
        if loader is None:
            loader = make_loader(cfg, build_split(cfg, args.split), device)
        with torch.no_grad():
            pred = predict(model_from_checkpoint(ckpt, device), loader, device)
        if near is None:
            near = reach_mask(pred["prev"], args.k)
            valid = pred["valid"].bool()
            pos = (pred["y"] > 0.5) & valid
            share = (pos & ~near).sum().item() / pos.sum().item()
            print(f"{args.split}: {pos.sum().item()} fire pixels, {share:.1%} farther than "
                  f"{args.k} px from the day-J fire")
        probs = torch.sigmoid(pred["logit"])
        row = {"model": name, "seed": r["seed"], "fraction": args.fraction,
               "run_name": r["run_name"],
               "auc_pr_all": masked_auc_pr(probs, pred["y"], pred["valid"]),
               "auc_pr_near": masked_auc_pr(probs, pred["y"], pred["valid"] & near),
               "auc_pr_far": masked_auc_pr(probs, pred["y"], pred["valid"] & ~near)}
        rows.append(row)
        print(f"  {name:20s} s{r['seed']}  all {row['auc_pr_all']:.4f}  near "
              f"{row['auc_pr_near']:.4f}  far {row['auc_pr_far']:.4f}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nmean over the seeds ({args.split}, fraction {args.fraction}, K = {args.k})")
    print(f"{'':22s}{'all':>8s}{'near':>8s}{'far':>8s}   near - U-Net (per seed)")
    ref = {r["seed"]: r for r in rows if r["model"] == "unet"}
    labels = [m for m in MODELS if any(r["model"] == m for r in rows)]
    labels += [m for m in dict.fromkeys(r["model"] for r in rows) if m not in labels]
    for m in labels:
        sel = [r for r in rows if r["model"] == m]
        if not sel:
            continue
        mean = {k: np.mean([r[k] for r in sel]) for k in ("auc_pr_all", "auc_pr_near",
                                                           "auc_pr_far")}
        diffs = [r["auc_pr_near"] - ref[r["seed"]]["auc_pr_near"] for r in sel
                 if r["seed"] in ref]
        print(f"{m:22s}{mean['auc_pr_all']:8.4f}{mean['auc_pr_near']:8.4f}"
              f"{mean['auc_pr_far']:8.4f}   {np.mean(diffs):+.4f} "
              f"({' '.join(f'{d:+.3f}' for d in diffs)})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
