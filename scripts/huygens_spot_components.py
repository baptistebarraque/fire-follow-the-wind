"""What does spontaneous ignition change in unet_huygens? Components of the prediction.

With ``model.spot_ignition``, the encoder also predicts a field ``s(x)``: the probability
that a pixel ignites without being reached by the propagation (``1 - m <- (1 - m)(1 - s)``
at each step). This script splits the prediction of each run into

* ``full``: the prediction of the model (propagation + s);
* ``prop``: the same propagation with ``s`` removed (same R, w, e);
* ``s``: the field ``s`` alone, used as a score (runs with spot ignition only),

and computes the AUC-PR of each on all pixels, ``near`` (within K pixels of the day-J
fire, reachable by the propagation) and ``far`` (out of reach). It also reports the mean
and median of ``R`` on the front (unburnt pixels within 2 px of the day-J fire), to see
whether ``s`` takes over part of the work of the propagation.

The runs are read from ``--csv`` (default ``results/ablation_huygens.csv``, written by
``scripts/analyze_huygens_options.py``) and their folders from the sweep states::

    python scripts/huygens_spot_components.py [--split val|test] [--fraction 1.0]
        [--labels unet_huygens unet_huygens+spot]

Labels as in ``scripts/huygens_gap.py`` (``unet_huygens``, ``unet_huygens+spot``,
``unet_huygens+d4``, ``unet_huygens+spot+d4``).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from huygens_gap import reach_mask, run_dir, run_label  # noqa: E402

from src.constants import PREV_FIRE_IDX  # noqa: E402
from src.evaluate import build_split, load_checkpoint, make_loader, model_from_checkpoint  # noqa: E402
from src.metrics import masked_auc_pr  # noqa: E402

PARTS = ("full", "prop", "s")
FRONT_PX = 2


@torch.no_grad()
def components(model: torch.nn.Module, loader) -> dict[str, torch.Tensor]:
    """Logits of the full prediction, of the propagation without ``s`` and of ``s``
    (if predicted), with the targets, the day-J fire and ``R`` on the front."""
    out: dict[str, list[torch.Tensor]] = {k: [] for k in (*PARTS, "y", "valid", "prev",
                                                           "R_front")}
    prop = model.propagation
    for batch in loader:
        x = batch["x"]
        f = model.encoder(x)
        m0 = x[:, PREV_FIRE_IDX:PREV_FIRE_IDX + 1]
        out["full"].append(prop(m0, f["R"], f["w"], e=f.get("e"), s=f.get("s"),
                                return_logits=True)[:, 0])
        out["prop"].append(prop(m0, f["R"], f["w"], e=f.get("e"), s=None,
                                return_logits=True)[:, 0])
        if "s" in f:
            out["s"].append(torch.logit(f["s"][:, 0].clamp(1e-7, 1 - 1e-7)))
        prev = x[:, PREV_FIRE_IDX]
        front = reach_mask(prev, FRONT_PX) & (prev <= 0.5)
        out["R_front"].append(f["R"][:, 0][front])
        out["y"].append(batch["y"])
        out["valid"].append(batch["valid"])
        out["prev"].append(prev)
    return {k: torch.cat(v) for k, v in out.items() if v}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--labels", nargs="+", default=["unet_huygens", "unet_huygens+spot"])
    p.add_argument("--csv", default=str(ROOT / "results" / "ablation_huygens.csv"))
    p.add_argument("--state", nargs="+",
                   default=[str(ROOT / "results" / "kaggle_2x2D4"),
                            str(ROOT / "results" / "kaggle_train_ablation")],
                   help="sweep states holding the run folders, searched in order")
    p.add_argument("--data", default=str(ROOT / "data" / "processed"))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--out", default=None,
                   help="default: results/huygens_spot_components[_test].csv")
    args = p.parse_args()
    out_path = Path(args.out).resolve() if args.out else ROOT / "results" / (
        "huygens_spot_components" + ("" if args.split == "val" else f"_{args.split}")
        + ".csv")

    with open(args.csv, newline="", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f) if float(r["fraction"]) == args.fraction
                and run_label(r) in args.labels]
    runs.sort(key=lambda r: (args.labels.index(run_label(r)), r["seed"]))
    states = [Path(s) for s in args.state]
    device = torch.device("cpu")
    loader, rows = None, []
    for r in runs:
        ckpt = load_checkpoint(run_dir(r["run_name"], states))
        cfg = ckpt["config"]
        cfg["data"]["dir"] = args.data
        cfg["train"]["num_workers"] = 0
        if loader is None:
            loader = make_loader(cfg, build_split(cfg, args.split), device)
        t = components(model_from_checkpoint(ckpt, device), loader)
        near = reach_mask(t["prev"], args.k)
        y, valid = t["y"], t["valid"].bool()
        row = {"model": run_label(r), "seed": r["seed"], "fraction": args.fraction,
               "run_name": r["run_name"],
               "R_front_mean": t["R_front"].mean().item(),
               "R_front_median": t["R_front"].median().item()}
        for part in PARTS:
            for zone, mask in (("all", valid), ("near", valid & near),
                               ("far", valid & ~near)):
                row[f"{part}_{zone}"] = (masked_auc_pr(torch.sigmoid(t[part]), y, mask)
                                         if part in t else float("nan"))
        rows.append(row)
        print(f"  {row['model']:20s} s{row['seed']}  R front {row['R_front_mean']:.3f}  "
              + "  ".join(f"{part} {row[f'{part}_all']:.3f}/{row[f'{part}_near']:.3f}/"
                          f"{row[f'{part}_far']:.3f}" for part in PARTS),
              flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nmean over the seeds ({args.split}, fraction {args.fraction}, K = {args.k}); "
          "AUC-PR all / near / far")
    print(f"{'':22s}{'R front':>9s}" + "".join(f"{part:>21s}" for part in PARTS))
    for label in args.labels:
        sel = [r for r in rows if r["model"] == label]
        if not sel:
            continue
        line = f"{label:22s}{np.mean([r['R_front_mean'] for r in sel]):9.3f}"
        for part in PARTS:
            line += "   " + "/".join(f"{np.mean([r[f'{part}_{z}'] for r in sel]):.3f}"
                                     for z in ("all", "near", "far"))
        print(line)
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
