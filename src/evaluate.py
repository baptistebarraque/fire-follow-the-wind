"""Evaluation of trained runs on the test split, and D4 equivariance test (SPEC §5.2-5.3).

Test metrics
    For each run folder (``runs/<run_name>/`` written by ``train.py``), the best checkpoint
    ``best.pt`` is evaluated on ``--split`` (``test`` by default) with the same code as the
    validation (``train.predict`` and ``train.evaluate``), at the **F1 threshold tuned on
    validation** and stored in the checkpoint: nothing is tuned on the test split. One line
    per run is appended to ``--out`` (``results/test_metrics.csv``), with the columns of
    ``results/metrics.csv`` (``train.CSV_COLUMNS``) and ``split = test``.

Equivariance test (``--equivariance-test``)
    For every input ``x`` of the split and every element ``g`` of D4, the gap between the
    prediction on the transformed input and the transformed prediction::

        | sigmoid(model(apply_d4(x, g))) - transform_spatial(sigmoid(model(x)), g) |

    on probabilities, over every pixel. It is ~0 (rounding error) for an equivariant model
    (``equi``, ``equi_huygens``, and the persistence), and not for the U-Net, even trained
    with D4 augmentation. One line per run is appended to ``--eq-out``
    (``results/equivariance.csv``): maximum and mean gap over all elements, and the maximum
    gap per non-identity element. ``--double`` runs it in float64, where the rounding error
    of an equivariant model falls to ~1e-12.

Usage (from the repository root; quote the patterns so that the shell does not expand
them, they are expanded here, also under Windows)::

    python src/evaluate.py "runs/unet_bce-w3.0_*"                    # test metrics
    python src/evaluate.py runs/<run_name> --equivariance-test       # + equivariance test
    python src/evaluate.py runs/<run_name> --split val               # reproduces val metrics
    python src/evaluate.py --config configs/equi_huygens.yaml --equivariance-test

With ``--config`` the model is built from the config **without training** (random
weights, seed ``seed``): only the equivariance test is run, as a check of the architecture.

``--override KEY=VALUE`` also applies to the config stored in each checkpoint, but only to
the keys that do not change the results (``train.RESULT_INDEPENDENT_KEYS``: data folder,
``in_memory``, device, workers...). A run trained on another machine keeps the data path
of that machine; point it to the local data::

    python src/evaluate.py "runs/*" --override data.dir=data/processed
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import d4  # noqa: E402
from src.dataset import FakeDataset, NDWSDataset  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import (  # noqa: E402
    RESULT_INDEPENDENT_KEYS,
    _cli_path,
    append_metrics_row,
    build_config,
    evaluate,
    merge,
    parse_overrides,
    predict,
    resolve_device,
    resolve_path,
    results_row,
    seed_everything,
)

TEST_CSV = "results/test_metrics.csv"
EQUIVARIANCE_CSV = "results/equivariance.csv"
NON_IDENTITY = [g for g in range(d4.ORDER) if g != d4.IDENTITY]
EQ_COLUMNS = [
    "timestamp", "run_name", "model", "augment_d4", "split", "n_samples", "dtype",
    "max_gap", "mean_gap", *(f"max_gap_g{g}" for g in NON_IDENTITY),
]
# Fake splits: the same seeds as train.build_datasets for val, a new one for test.
_FAKE_SEEDS = {"val": 1, "test": 2}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_checkpoint(path: str | Path) -> dict:
    """``best.pt`` of a run (a run folder or the file itself). Holds ``config``,
    ``run_name``, ``model`` (state dict), ``epoch`` and ``val`` (validation metrics of
    that epoch, with the tuned ``threshold``)."""
    path = Path(path)
    if path.is_dir():
        path = path / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint {path}")
    # weights_only=False: the checkpoint also holds the config dict (our own files).
    return torch.load(path, map_location="cpu", weights_only=False)


def run_overrides(overrides: dict) -> dict:
    """Check that the nested ``overrides`` touch only ``RESULT_INDEPENDENT_KEYS`` (those
    may differ from the training machine, the others would change the model or its
    results) and return them."""
    allowed = {".".join(k) for k in RESULT_INDEPENDENT_KEYS}

    def walk(d: dict, prefix: str = "") -> None:
        for key, value in d.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(value, f"{name}.")
            elif name not in allowed:
                raise KeyError(f"--override {name!r} on a trained run: only "
                               f"{sorted(allowed)} can be overridden")

    walk(overrides)
    return overrides


def build_split(cfg: dict, split: str) -> Dataset:
    """Dataset of ``split`` (``val`` or ``test``), never augmented; a ``FakeDataset`` when
    ``data.fake`` is set."""
    d = cfg["data"]
    if d["fake"]:
        return FakeDataset(n=max(1, d["fake_n"] // 2), seed=_FAKE_SEEDS[split])
    return NDWSDataset(resolve_path(d["dir"]), split, in_memory=d["in_memory"])


def make_loader(cfg: dict, dataset: Dataset, device: torch.device) -> DataLoader:
    t = cfg["train"]
    return DataLoader(dataset, batch_size=t["batch_size"], shuffle=False,
                      num_workers=t["num_workers"], pin_memory=device.type == "cuda",
                      persistent_workers=False)


def model_from_checkpoint(ckpt: dict, device: torch.device) -> torch.nn.Module:
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def expand_runs(patterns: list[str]) -> list[Path]:
    """Run folders matching ``patterns`` (glob patterns, relative to the current folder
    or to the repository root), in sorted order and without duplicates. Only folders
    holding a ``best.pt`` are kept; a pattern that matches none is an error."""
    runs: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) or sorted(glob.glob(str(resolve_path(pattern))))
        found = [Path(m) for m in matches if (Path(m) / "best.pt").exists()
                 or (Path(m).name == "best.pt" and Path(m).is_file())]
        if not found:
            raise FileNotFoundError(f"no run folder with a best.pt matches {pattern!r}")
        for path in found:
            path = path.parent if path.name == "best.pt" else path
            if path.resolve() not in {r.resolve() for r in runs}:
                runs.append(path)
    return runs


# --------------------------------------------------------------------------------------
# Test metrics
# --------------------------------------------------------------------------------------


def evaluate_run(
    run_dir: str | Path,
    split: str = "test",
    device: torch.device | None = None,
    max_batches: int | None = None,
    overrides: dict | None = None,
) -> dict:
    """Metrics of the best checkpoint of ``run_dir`` on ``split``, at the validation
    threshold. ``overrides`` (nested, ``run_overrides``) change the stored config, e.g. the
    data folder. Returns a results row (``train.CSV_COLUMNS``)."""
    ckpt = load_checkpoint(run_dir)
    cfg = merge(ckpt["config"], run_overrides(overrides or {}))
    device = device or resolve_device(cfg["train"]["device"])
    model = model_from_checkpoint(ckpt, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loader = make_loader(cfg, build_split(cfg, split), device)
    metrics = evaluate(predict(model, loader, device, max_batches), build_loss(cfg),
                       threshold=ckpt["val"]["threshold"])
    return results_row(cfg, ckpt["run_name"], n_params, ckpt["epoch"], split, metrics)


# --------------------------------------------------------------------------------------
# Equivariance test
# --------------------------------------------------------------------------------------


@torch.no_grad()
def equivariance_test(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | None = None,
    max_batches: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict:
    """Gap between ``model(g . x)`` and ``g . model(x)`` on probabilities, for the 8
    elements of D4 (the identity gives 0 by construction and is skipped).

    Inputs act through ``d4.apply_d4`` (the wind is rotated too), the output logit is an
    invariant scalar field and acts through ``d4.transform_spatial``. The model is put in
    eval mode and converted to ``dtype``.

    Returns ``max_gap`` and ``mean_gap`` (over every element, sample and pixel),
    ``max_gap_g<g>`` for each non-identity element, and ``n_samples``.
    """
    device = device or torch.device("cpu")
    model = model.to(device=device, dtype=dtype).eval()
    max_per_g = {g: 0.0 for g in NON_IDENTITY}
    total, count, n_samples = 0.0, 0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = batch["x"].to(device=device, dtype=dtype)
        ref = torch.sigmoid(model(x))
        for g in NON_IDENTITY:
            gap = (torch.sigmoid(model(d4.apply_d4(x, g))) - d4.transform_spatial(ref, g)).abs()
            max_per_g[g] = max(max_per_g[g], gap.max().item())
            total += gap.double().sum().item()
            count += gap.numel()
        n_samples += x.shape[0]
    if n_samples == 0:
        raise ValueError("empty loader")
    return {
        "n_samples": n_samples,
        "max_gap": max(max_per_g.values()),
        "mean_gap": total / count,
        **{f"max_gap_g{g}": v for g, v in max_per_g.items()},
    }


def equivariance_row(cfg: dict, run_name: str, split: str, dtype: torch.dtype,
                     result: dict) -> dict:
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "model": cfg["model"]["name"],
        "augment_d4": cfg["data"]["augment_d4"],
        "split": split,
        "dtype": str(dtype).replace("torch.", ""),
        **result,
    }
    return {k: (f"{row[k]:.3e}" if isinstance(row[k], float) else row[k]) for k in EQ_COLUMNS}


def append_row(path: Path, row: dict, columns: list[str]) -> None:
    """Append ``row`` to ``path``, writing the header if the file is new; refuses a file
    with other columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != columns:
            raise ValueError(f"{path} has columns {header}, expected {columns}")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> dict[str, list[dict]]:
    p = argparse.ArgumentParser(description="Evaluate runs on the test split (module doc).")
    p.add_argument("runs", nargs="*", help="run folders or glob patterns (quoted)")
    p.add_argument("--config", type=str,
                   help="untrained model from a config: equivariance test only")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="dotted config key (repeatable); on trained runs only the "
                        "keys that do not change the results, e.g. data.dir")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--equivariance-test", action="store_true",
                   help="also run the D4 equivariance test")
    p.add_argument("--double", action="store_true", help="equivariance test in float64")
    p.add_argument("--max-batches", type=int, default=None,
                   help="limit the number of batches (quick check)")
    p.add_argument("--device", type=str, default=None, help="overrides train.device")
    p.add_argument("--out", type=str, default=TEST_CSV, help="test metrics CSV")
    p.add_argument("--eq-out", type=str, default=EQUIVARIANCE_CSV, help="equivariance CSV")
    p.add_argument("--no-write", action="store_true", help="print only, write no CSV")
    args = p.parse_args(argv)

    if bool(args.runs) == bool(args.config):
        p.error("give run folders, or --config (not both)")
    if args.config and not args.equivariance_test:
        p.error("--config evaluates an untrained model: only with --equivariance-test")
    dtype = torch.float64 if args.double else torch.float32
    out = {"metrics": [], "equivariance": []}

    if args.config:
        cfg = build_config(_cli_path(args.config), parse_overrides(args.override))
        seed_everything(cfg["seed"])
        device = torch.device(args.device) if args.device else resolve_device(
            cfg["train"]["device"])
        targets = [(cfg, f"untrained_{cfg['name']}", build_model(cfg), device)]
    else:
        overrides = run_overrides(parse_overrides(args.override))
        targets = []
        for run_dir in expand_runs(args.runs):
            ckpt = load_checkpoint(run_dir)
            cfg = merge(ckpt["config"], overrides)
            device = torch.device(args.device) if args.device else resolve_device(
                cfg["train"]["device"])
            targets.append((cfg, ckpt["run_name"], run_dir, device))

    for i, (cfg, run_name, model_or_dir, device) in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] {run_name} ({args.split}, {device})")
        t0 = time.perf_counter()
        if not args.config:
            row = evaluate_run(model_or_dir, args.split, device, args.max_batches,
                               overrides)
            print(f"  auc_pr {row['auc_pr']}  ignition {row['auc_pr_ignition']}  "
                  f"f1 {row['f1']} @ {row['threshold']}  brier {row['brier']}")
            if not args.no_write:
                append_metrics_row(resolve_path(args.out), row)
            out["metrics"].append(row)
        if args.equivariance_test:
            model = (model_or_dir if args.config
                     else model_from_checkpoint(load_checkpoint(model_or_dir), device))
            loader = make_loader(cfg, build_split(cfg, args.split), device)
            result = equivariance_test(model, loader, device, args.max_batches, dtype)
            row = equivariance_row(cfg, run_name, args.split, dtype, result)
            print(f"  equivariance ({row['dtype']}, {row['n_samples']} samples): "
                  f"max gap {row['max_gap']}, mean gap {row['mean_gap']}")
            if not args.no_write:
                append_row(resolve_path(args.eq_out), row, EQ_COLUMNS)
            out["equivariance"].append(row)
        print(f"  {time.perf_counter() - t0:.0f}s")
    return out


if __name__ == "__main__":
    main()
