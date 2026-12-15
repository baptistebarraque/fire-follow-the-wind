"""Overfit one small batch of real NDWS samples: sanity check of a model, the loss and the data.

A model that cannot drive the training loss towards zero on 16 samples has a bug (wrong
target, broken gradients, bad normalization...). This script does not replace
``prepare_data.py``: data reading is minimal and normalization statistics are computed on
the batch itself.

Usage (from the repository root)::

    python scripts/overfit_batch.py --model unet
    python scripts/overfit_batch.py --model equi --steps 300
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.models import build_model  # noqa: E402

DEFAULT_TFRECORD = (
    ROOT / "data" / "raw" / "archive(1)" / "next_day_wildfire_spread_train_00.tfrecord"
)
SIZE = 64


def wind_to_uv(th_deg: np.ndarray, vs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GRIDMET wind (direction it blows *from*, degrees clockwise from north) -> (u east, v north).

    The vector points where the wind pushes the fire (SPEC §3.2).
    """
    theta = np.deg2rad(th_deg)
    return -vs * np.sin(theta), -vs * np.cos(theta)


def read_samples(path: Path, n_scan: int) -> tuple[np.ndarray, np.ndarray]:
    """First ``n_scan`` records -> x (N, 12, 64, 64) in ``CHANNELS`` order, y (N, 64, 64)."""
    from tfrecord.reader import tfrecord_loader

    xs, ys = [], []
    for i, rec in enumerate(tfrecord_loader(str(path), None)):
        if i >= n_scan:
            break
        f = {k: v.reshape(SIZE, SIZE) for k, v in rec.items()}
        f["u"], f["v"] = wind_to_uv(f["th"], f["vs"])
        xs.append(np.stack([f[c] for c in CHANNELS]))
        ys.append(f["FireMask"])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def normalize(x: np.ndarray) -> np.ndarray:
    """Batch statistics. Scalars: per-channel standardization. Wind: one common scale for
    (u, v) (per-component statistics would break equivariance). Fire mask: kept in {0, 1}."""
    x = x.copy()
    iu, iv = VECTOR_IDX
    for c in range(x.shape[1]):
        if c in (iu, iv, PREV_FIRE_IDX):
            continue
        x[:, c] = (x[:, c] - x[:, c].mean()) / (x[:, c].std() + 1e-6)
    scale = np.sqrt((x[:, iu] ** 2 + x[:, iv] ** 2).mean()) + 1e-6
    x[:, [iu, iv]] /= scale
    x[:, PREV_FIRE_IDX] = np.clip(x[:, PREV_FIRE_IDX], 0.0, 1.0)  # unknown (-1) -> 0
    return x


def masked_bce(logit: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, pos_weight: float):
    loss = F.binary_cross_entropy_with_logits(
        logit[:, 0], y, pos_weight=torch.tensor(pos_weight, device=y.device), reduction="none"
    )
    return (loss * valid).sum() / valid.sum()


def scores(pred: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """F1 and IoU of a binary prediction on valid pixels."""
    pred, y = pred[valid].bool(), y[valid].bool()
    tp = (pred & y).sum().item()
    fp = (pred & ~y).sum().item()
    fn = (~pred & y).sum().item()
    return {
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="unet", help="model name for build_model (unet, equi)")
    p.add_argument("--base-channels", type=int, default=None)
    p.add_argument("--tfrecord", type=Path, default=DEFAULT_TFRECORD)
    p.add_argument("--n-scan", type=int, default=300, help="records read to pick the batch")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pos-weight", type=float, default=3.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x, y_raw = read_samples(args.tfrecord, args.n_scan)
    # Batch = the samples with the most fire tomorrow (otherwise many targets are empty).
    idx = np.argsort(-(y_raw == 1).sum(axis=(1, 2)))[: args.batch_size]
    x, y_raw = normalize(x[idx]), y_raw[idx]
    x = torch.from_numpy(x).to(device)
    y = torch.from_numpy((y_raw == 1).astype(np.float32)).to(device)
    valid = torch.from_numpy(y_raw != -1).to(device)
    prev = x[:, PREV_FIRE_IDX] > 0.5

    print(f"batch: {tuple(x.shape)}, fire pixels today {int(prev.sum())}, "
          f"tomorrow {int(y.sum())}, unknown {int((~valid).sum())}")
    print(f"persistence baseline on this batch: {scores(prev, y, valid)}")

    cfg = {"model": {"name": args.model}}
    if args.base_channels is not None:
        cfg["model"]["base_channels"] = args.base_channels
    model = build_model(cfg).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"model {args.model}: {n_params:,} parameters, device {device}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        logit = model(x)
        loss = masked_bce(logit, y, valid, args.pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.log_every == 0 or step == 1:
            s = scores(logit.detach()[:, 0] > 0, y, valid)
            elapsed = time.perf_counter() - t0
            print(f"step {step:4d}  loss {loss.item():.4f}  f1 {s['f1']:.3f}  iou {s['iou']:.3f}"
                  f"  ({elapsed / step:.2f} s/step)")

    model.eval()
    with torch.no_grad():
        s = scores(model(x)[:, 0] > 0, y, valid)
    print(f"final (eval mode): f1 {s['f1']:.3f}  iou {s['iou']:.3f}")


if __name__ == "__main__":
    main()
