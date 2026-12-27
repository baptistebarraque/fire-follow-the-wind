"""Does the push direction w(x) learned by a Huygens model follow the wind?

For each Huygens checkpoint of the main ablation (``results/ablation.csv``), on a split,
this script compares w(x) with two physical directions, on the pixels of the fire front:
the band of unburnt pixels within ``--band`` pixels (Chebyshev) of the day-J fire, where
w steers the first propagation steps. Scores, pooled over the pixels of the split:

* ``cos_wind``: mean of cos(w, wind), weighted by R (a direction matters where the fire
  spreads); 1 = w points downwind, 0 = unrelated, -1 = upwind;
* ``cos_wind_shuffled``: the same with the wind of another sample (fixed random
  permutation). It is the chance level: NDWS has a prevailing wind, so a w with a fixed
  direction would get ``cos_wind`` > 0 without reading the wind. Only
  ``cos_wind - cos_wind_shuffled`` measures what w takes from the wind;
* ``cos_upslope``: the same with the upslope direction (gradient of elevation), the other
  physical driver of the spread, and its shuffled control;
* ``frac_samples_pos``: share of samples whose (R-weighted) mean cos(w, wind) is positive;
* ``w_norm``: R-weighted mean of |w|, and ``rate_ratio`` = exp(2 kappa |w|), the ratio of
  the downwind to the upwind spread rate it implies (1 = isotropic).

Pixels where the wind (resp. the slope) is below ``--min-norm`` (in normalized units) are
left out of the corresponding score: their direction is noise.

Usage: ``python scripts/huygens_wind_alignment.py [--split val] [--fraction 1.0]``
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

from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.evaluate import build_split, load_checkpoint, make_loader, model_from_checkpoint  # noqa: E402

MODELS = ["unet_huygens", "equi_huygens"]
ELEV_IDX = CHANNELS.index("elevation")


def front_band(prev: torch.Tensor, band: int) -> torch.Tensor:
    """(N, H, W) bool: unburnt pixels within ``band`` pixels (Chebyshev) of the day-J fire."""
    fire = (prev > 0.5).float().unsqueeze(1)
    near = F.max_pool2d(fire, 2 * band + 1, stride=1, padding=band)[:, 0] > 0
    return near & (prev <= 0.5)


def upslope(elev: torch.Tensor) -> torch.Tensor:
    """(N, 2, H, W) elevation gradient in (east, north) components (row 0 = north)."""
    d_row = torch.zeros_like(elev)
    d_col = torch.zeros_like(elev)
    d_row[:, 1:-1] = (elev[:, 2:] - elev[:, :-2]) / 2
    d_col[:, :, 1:-1] = (elev[:, :, 2:] - elev[:, :, :-2]) / 2
    return torch.stack([d_col, -d_row], dim=1)


def weighted_cos(w: torch.Tensor, ref: torch.Tensor, weight: torch.Tensor,
                 mask: torch.Tensor, min_norm: float) -> tuple[float, torch.Tensor]:
    """Pooled weighted mean of cos(w, ref) over ``mask`` (pixels where |ref| >= min_norm
    and |w| > 0), and the per-sample weighted means (nan for a sample without pixels)."""
    nw, nr = w.norm(dim=1), ref.norm(dim=1)
    cos = (w * ref).sum(dim=1) / (nw * nr).clamp_min(1e-12)
    m = mask & (nr >= min_norm) & (nw > 0)
    wt = weight * m
    per_sample = (cos * wt).sum(dim=(1, 2)) / wt.sum(dim=(1, 2))
    return float((cos * wt).sum() / wt.sum()), per_sample


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--state", default=str(ROOT / "results" / "kaggle_train_ablation"))
    p.add_argument("--data", default=str(ROOT / "data" / "processed"))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--band", type=int, default=2)
    p.add_argument("--min-norm", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0, help="seed of the shuffling permutation")
    p.add_argument("--out", default=None,
                   help="default: results/huygens_wind_alignment[_test].csv")
    args = p.parse_args()
    out = Path(args.out).resolve() if args.out else ROOT / "results" / (
        "huygens_wind_alignment" + ("" if args.split == "val" else f"_{args.split}") + ".csv")

    with open(ROOT / "results" / "ablation.csv", newline="", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f)
                if r["model"] in MODELS and float(r["fraction"]) == args.fraction]
    device = torch.device("cpu")
    loader, inputs, rows = None, None, []
    for r in runs:
        ckpt = load_checkpoint(Path(args.state) / "runs" / r["run_name"])
        cfg = ckpt["config"]
        cfg["data"]["dir"] = args.data
        cfg["train"]["num_workers"] = 0
        if loader is None:
            loader = make_loader(cfg, build_split(cfg, args.split), device)
        model = model_from_checkpoint(ckpt, device)
        R, w, xs = [], [], []
        with torch.no_grad():
            for batch in loader:
                f = model.encoder(batch["x"])
                R.append(f["R"][:, 0])
                w.append(f["w"])
                if inputs is None:
                    xs.append(batch["x"][:, [VECTOR_IDX[0], VECTOR_IDX[1], ELEV_IDX,
                                             PREV_FIRE_IDX]])
        R, w = torch.cat(R), torch.cat(w)
        if inputs is None:
            x = torch.cat(xs)
            wind, prev = x[:, :2], x[:, 3]
            slope = upslope(x[:, 2])
            mask = front_band(prev, args.band)
            perm = torch.from_numpy(np.random.default_rng(args.seed).permutation(len(x)))
            inputs = {"wind": wind, "slope": slope, "mask": mask,
                      "wind_shuf": wind[perm], "slope_shuf": slope[perm]}
            print(f"{args.split}: {len(x)} samples, {int(mask.sum())} front pixels "
                  f"(band {args.band} px)")
        mask = inputs["mask"]
        cos_wind, per_sample = weighted_cos(w, inputs["wind"], R, mask, args.min_norm)
        per_sample = per_sample[~per_sample.isnan()]
        kappa = model.propagation.kappa
        w_norm = float((w.norm(dim=1) * R * mask).sum() / (R * mask).sum())
        row = {"model": r["model"], "seed": r["seed"], "fraction": args.fraction,
               "run_name": r["run_name"],
               "cos_wind": cos_wind,
               "cos_wind_shuffled": weighted_cos(w, inputs["wind_shuf"], R, mask,
                                                 args.min_norm)[0],
               "cos_upslope": weighted_cos(w, inputs["slope"], R, mask, args.min_norm)[0],
               "cos_upslope_shuffled": weighted_cos(w, inputs["slope_shuf"], R, mask,
                                                    args.min_norm)[0],
               "frac_samples_pos": float((per_sample > 0).float().mean()),
               "w_norm": w_norm,
               "rate_ratio": float(np.exp(2 * kappa * w_norm))}
        rows.append(row)
        print(f"  {r['model']:13s} s{r['seed']}  " + "  ".join(
            f"{k} {row[k]:+.3f}" for k in ("cos_wind", "cos_wind_shuffled", "cos_upslope",
                                           "cos_upslope_shuffled", "frac_samples_pos",
                                           "w_norm", "rate_ratio")), flush=True)

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    keys = ["cos_wind", "cos_wind_shuffled", "cos_upslope", "cos_upslope_shuffled",
            "frac_samples_pos", "w_norm", "rate_ratio"]
    print(f"\nmean over the seeds ({args.split}, fraction {args.fraction})")
    print(f"{'':14s}" + "".join(f"{k[:12]:>13s}" for k in keys))
    for m in MODELS:
        sel = [r for r in rows if r["model"] == m]
        if sel:
            print(f"{m:14s}" + "".join(f"{np.mean([r[k] for r in sel]):13.3f}" for k in keys))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
