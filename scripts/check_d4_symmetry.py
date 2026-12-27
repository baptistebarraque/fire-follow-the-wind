"""Is the NDWS data itself D4-symmetric? Anisotropy of the fire masks.

The equivariant U-Net assumes that a rotated or mirrored sample is as likely as the
original one. This script measures, on the processed data (row 0 = north):

* the ratio of east-west to north-south contacts between fire pixels (train split; 1 for
  a D4-symmetric dataset), for the fire of day J and of day J+1;
* the AUC-PR of the position prior (``configs/position.yaml``: training frequency of fire
  at each pixel), as it is and averaged over the 8 elements of D4. The loss of AUC-PR is
  what a D4-invariant model cannot learn from the position alone.

Usage: ``python scripts/check_d4_symmetry.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import PREV_FIRE_IDX  # noqa: E402
from src.metrics import masked_auc_pr  # noqa: E402

DATA = ROOT / "data" / "processed"


def contact_ratio(fire: np.ndarray) -> float:
    """East-west / north-south contacts between fire pixels, ``fire`` (N, H, W) bool."""
    east_west = np.count_nonzero(fire[:, :, 1:] & fire[:, :, :-1])
    north_south = np.count_nonzero(fire[:, 1:] & fire[:, :-1])
    return east_west / north_south


def d4_mean(field: np.ndarray) -> np.ndarray:
    """Mean of a square field over its 8 rotations and reflections."""
    turned = [np.rot90(field, k) for k in range(4)]
    return np.mean(turned + [np.fliplr(t) for t in turned], axis=0)


def main() -> None:
    x = np.load(DATA / "train_x.npy", mmap_mode="r")
    y = np.load(DATA / "train_y.npy")
    print(f"east-west / north-south contacts, day J:   "
          f"{contact_ratio(np.asarray(x[:, PREV_FIRE_IDX]) == 1):.3f}")
    print(f"east-west / north-south contacts, day J+1: {contact_ratio(y == 1):.3f}")
    prior = (y == 1).sum(0) / np.maximum((y >= 0).sum(0), 1)
    for split in ("val", "test"):
        target = np.load(DATA / f"{split}_y.npy")
        valid = torch.from_numpy(target >= 0)
        fire = torch.from_numpy((target == 1).astype(np.float32))
        scores = [masked_auc_pr(torch.from_numpy(np.broadcast_to(p, target.shape).copy()),
                                fire, valid) for p in (prior, d4_mean(prior))]
        print(f"position prior, AUC-PR on {split}: {scores[0]:.3f}, "
              f"averaged over D4: {scores[1]:.3f}")


if __name__ == "__main__":
    main()
