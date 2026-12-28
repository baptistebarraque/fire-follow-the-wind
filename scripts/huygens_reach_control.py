"""Does the propagation of unet_huygens do more than bound its reach? (quoted in the poster)

The model predicts ``m16 (1 - e)``. On the trained checkpoints (100 % of the data, test
split, no retraining), this control scores variants of that prediction:

* ``full``: ``m16 (1 - e)``, the prediction of the model;
* ``mask``: ``m16`` replaced by a binary mask, 1 within 16 pixels of the day-J fire;
* ``no_w``: the push direction ``w`` set to 0;
* ``no_e``: ``m16`` alone, without the extinction.

AUC-PR on all pixels, ``near`` (within 16 pixels of the day-J fire) and ``near_new``
(``near``, not burning on day J). The variants use fields trained for ``full``: they tell
what the trained model relies on, not what a model trained without a part would learn.

Usage (from the repository root, about 7 min per seed on 3 CPU threads)::

    python scripts/huygens_reach_control.py [--seeds 0 1 2] [--limit N] [--out FILE]

The run folders are read from the sweep states ``results/kaggle_*`` (not tracked).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from huygens_gap import reach_mask, run_dir, run_label  # noqa: E402

from src.constants import PREV_FIRE_IDX  # noqa: E402
from src.evaluate import build_split, load_checkpoint, make_loader, model_from_checkpoint  # noqa: E402
from src.metrics import masked_auc_pr  # noqa: E402

LABEL = "unet_huygens"
K = 16
VARIANTS = ("full", "mask", "no_w", "no_e")


@torch.no_grad()
def variants(model: torch.nn.Module, loader, limit: int | None) -> dict[str, torch.Tensor]:
    """Score of each variant, with the targets, the valid pixels and the zones."""
    out: dict[str, list[torch.Tensor]] = {}
    prop, seen = model.propagation, 0
    for batch in loader:
        x = batch["x"]
        prev = x[:, PREV_FIRE_IDX]
        near = reach_mask(prev, K)
        m0 = model.initial_fire(x)
        f = model.encoder(x)
        R, w, e = f["R"], f["w"], f["e"]
        parts = {
            "full": prop(m0, R, w, e=e, return_logits=True)[:, 0],
            "mask": near.float() * (1 - e[:, 0]),
            "no_w": prop(m0, R, torch.zeros_like(w), e=e, return_logits=True)[:, 0],
            "no_e": prop(m0, R, w, return_logits=True)[:, 0],
            "y": batch["y"], "valid": batch["valid"].bool(), "near": near, "new": prev <= 0.5,
        }
        for name, value in parts.items():
            out.setdefault(name, []).append(value.clone())
        seen += len(x)
        if limit and seen >= limit:
            break
    return {name: torch.cat(values) for name, values in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    p.add_argument("--limit", type=int, default=None, help="stop after N samples (quick check)")
    p.add_argument("--data", default=str(ROOT / "data" / "processed"))
    p.add_argument("--out", default=None,
                   help="default: results/huygens_reach_control_test.csv; with --limit, "
                        "nothing is written unless --out is given")
    args = p.parse_args()
    out_path = args.out
    if out_path is None and args.limit is None:
        out_path = ROOT / "results" / "huygens_reach_control_test.csv"

    with open(ROOT / "results" / "ablation_test.csv", newline="", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f) if float(r["fraction"]) == 1.0
                and run_label(r) == LABEL and r["seed"] in args.seeds]
    runs.sort(key=lambda r: r["seed"])
    states = sorted((ROOT / "results").glob("kaggle_*"))
    device = torch.device("cpu")
    rows = []
    for r in runs:
        ckpt = load_checkpoint(run_dir(r["run_name"], states))
        cfg = ckpt["config"]
        cfg["data"]["dir"] = args.data
        cfg["train"]["num_workers"] = 0
        loader = make_loader(cfg, build_split(cfg, "test"), device)
        t = variants(model_from_checkpoint(ckpt, device).eval(), loader, args.limit)
        near = t["valid"] & t["near"]
        for name in VARIANTS:
            row = {"model": LABEL, "seed": r["seed"], "fraction": 1.0,
                   "run_name": r["run_name"], "variant": name}
            for zone, mask in (("all", t["valid"]), ("near", near), ("near_new", near & t["new"])):
                row[f"auc_pr_{zone}"] = f"{masked_auc_pr(t[name], t['y'], mask):.4f}"
            rows.append(row)
            print(f"s{r['seed']} {name:5s} all {row['auc_pr_all']}  near {row['auc_pr_near']}  "
                  f"near_new {row['auc_pr_near_new']}", flush=True)

    if out_path:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"-> {out_path}")


if __name__ == "__main__":
    main()
