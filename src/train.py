"""Training and validation of every model (INIT_REPO §3.7, SPEC §5).

One loop for all architectures: every model maps ``x`` (B, 12, 64, 64) to a logit
(B, 1, 64, 64), and differs from the others only through its config (``model.*``,
``data.augment_d4``, ``train.*``). Same loss, same budget, same selection and same metrics
for all: only the model changes between two runs of a comparison.

* A model without trainable parameter (``persistence``, ``position``) is only evaluated,
  through the same code path, so that the baseline lands in the same results table; a
  model with a ``fit`` method (``position``) is first fitted in closed form on the train
  split.
* The best epoch is chosen on the validation **AUC-PR** (threshold-free, comparable across
  losses), never on the loss. The F1 threshold is tuned on validation for that epoch.
* Budget: ``train.epochs`` epochs, raised to make at least ``train.min_steps`` optimizer
  steps (``num_epochs``): a small train subset (fraction 0.1) gets more epochs, so that it
  is not compared under-trained. AdamW, with the learning rate decayed to 0 over the run
  by a per-step cosine (``train.scheduler``).
* Outputs: ``<out.dir>/<run_name>/`` (resolved ``config.yaml``, ``history.csv`` with one
  line per epoch, ``best.pt``) and one line appended to ``out.metrics_csv`` (validation
  split; the test split is for ``evaluate.py``, with the threshold stored in ``best.pt``).

Configs: ``configs/base.yaml`` holds every key with its default value; a config file only
overrides what changes. Merge order: base <- ``--config`` <- ablation point <- ``--override``.
A key missing from ``base.yaml`` is an error. Relative paths in configs are relative to the
repository root.

Usage (from the repository root)::

    python src/train.py --config configs/unet.yaml
    python src/train.py --config configs/unet.yaml --override loss.name=focal --override seed=1
    python src/train.py --config configs/dummy.yaml --dry-run
    python src/train.py --ablation configs/ablation.yaml
    python src/train.py --ablation configs/loss_comparison.yaml

``--dry-run``: 1 epoch of 2 training batches and 1 validation batch, on CPU, with
``FakeDataset`` if the processed data is missing; nothing is appended to the metrics CSV.

``--skip-done``: resume an interrupted sweep (e.g. a GPU session cut off). A run is skipped
when a finished run has the same config, up to the keys that do not change the results
(paths, device, workers: ``RESULT_INDEPENDENT_KEYS``). A run is finished when its line is
in ``out.metrics_csv`` and its ``config.yaml`` is in ``out.dir``, so keep both together.
An interrupted run (no line yet) starts again from epoch 1 in a new folder::

    python src/train.py --ablation configs/ablation.yaml --skip-done

``--only KEY=V1[,V2...]`` (repeatable) keeps a part of the sweep, e.g. one fraction or some
models; ``--max-hours H`` starts no new run after H hours, so that a time-limited session
(Kaggle: 12 h) ends cleanly. With ``--skip-done``, the same command resumes where it
stopped::

    python src/train.py --ablation configs/ablation.yaml --only data.fraction=0.1,0.25 \\
        --skip-done --max-hours 10
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.constants import PREV_FIRE_IDX  # noqa: E402
from src.dataset import FakeDataset, NDWSDataset  # noqa: E402
from src.losses import build_loss, loss_params  # noqa: E402
from src.metrics import best_threshold, compute_metrics  # noqa: E402
from src.models import build_model  # noqa: E402

BASE_CONFIG = ROOT / "configs" / "base.yaml"

# Columns of out.metrics_csv: INIT_REPO §2.6, plus augment_d4 (U-Net vs U-Net + D4),
# spot_ignition (Huygens option), best_epoch, ece, auc_pr_ignition (AUC-PR on the pixels
# not burning on day J), brier, and mean_prob against fire_rate (calibration in the large).
CSV_COLUMNS = [
    "timestamp", "run_name", "model", "seed", "fraction", "augment_d4", "K", "extinction",
    "spot_ignition", "loss", "n_params", "best_epoch", "split", "threshold", "auc_pr", "f1",
    "iou", "ece", "auc_pr_changed", "f1_changed", "iou_changed", "auc_pr_ignition", "brier",
    "mean_prob", "fire_rate",
]

# Short names of the loss parameters in run names and in the CSV.
_LOSS_ABBREV = {"pos_weight": "w", "gamma": "g", "alpha": "a", "normalize": "n"}

DRY_RUN_TRAIN_BATCHES = 2
DRY_RUN_VAL_BATCHES = 1

SCHEDULERS = ("cosine", "none")


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def resolve_path(path: str | Path) -> Path:
    """Absolute path; a relative path is taken from the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _cli_path(path: str | Path) -> Path:
    """Path given on the command line: relative to the current folder, else to the root."""
    path = Path(path)
    return path if path.exists() else resolve_path(path)


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge(base: dict, override: dict, where: str = "") -> dict:
    """Recursive merge of ``override`` into a copy of ``base``.

    Raises ``KeyError`` for a key absent from ``base`` and ``TypeError`` when a section is
    replaced by a plain value."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        name = f"{where}{key}"
        if key not in out:
            raise KeyError(f"unknown config key {name!r} (not in configs/base.yaml)")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"config key {name!r} is a section, got {value!r}")
            out[key] = merge(out[key], value, f"{name}.")
        else:
            out[key] = copy.deepcopy(value)
    return out


def dotted_to_nested(flat: dict) -> dict:
    """``{"train.lr": 1e-3}`` -> ``{"train": {"lr": 1e-3}}``."""
    nested: dict = {}
    for key, value in flat.items():
        *parents, leaf = key.split(".")
        d = nested
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = value
    return nested


def _parse_value(text: str):
    """YAML scalar, with ``1e-4`` read as a float (PyYAML reads it as a string)."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def parse_overrides(items: list[str]) -> dict:
    """``["train.lr=1e-4", "seed=1"]`` -> nested dict."""
    flat = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override must be KEY=VALUE, got {item!r}")
        flat[key.strip()] = _parse_value(value)
    return dotted_to_nested(flat)


def build_config(config: str | Path | None = None, *layers: dict) -> dict:
    """``base.yaml`` <- ``config`` file <- each nested dict of ``layers``, in order."""
    cfg = load_yaml(BASE_CONFIG)
    if config is not None:
        cfg = merge(cfg, load_yaml(config))
    for layer in layers:
        cfg = merge(cfg, layer)
    loss_params(cfg["loss"])  # check the loss and train sections early
    if cfg["train"]["scheduler"] not in SCHEDULERS:
        raise ValueError(f"unknown train.scheduler {cfg['train']['scheduler']!r}, "
                         f"expected one of {SCHEDULERS}")
    return cfg


def expand_ablation(spec: dict) -> list[tuple[Path | None, dict]]:
    """Runs of an ablation file, as ``(config path, flat dotted overrides)``.

    The file has three optional keys: ``configs`` (list of config files), ``variants`` (list
    of ``{dotted.key: value}``) and ``grid`` (``{dotted.key: [values]}``, Cartesian
    product). Runs = grid points x configs x variants, grid points outermost: every config
    and variant runs at the first grid point (e.g. seed 0) before the next one starts, so a
    sweep cut short still holds complete comparisons. The first grid key varies slowest."""
    unknown = set(spec) - {"configs", "variants", "grid"}
    if unknown:
        raise KeyError(f"unknown ablation keys {sorted(unknown)}")
    configs = [resolve_path(c) for c in spec.get("configs") or []] or [None]
    variants = spec.get("variants") or [{}]
    grid = spec.get("grid") or {}
    for key, values in grid.items():
        if not isinstance(values, list):
            raise TypeError(f"grid values of {key!r} must be a list, got {values!r}")
    combos = itertools.product(*grid.values())
    points = [dict(zip(grid, combo, strict=True)) for combo in combos]
    return [(c, {**v, **p}) for p in points for c in configs for v in variants]


def loss_tag(loss_cfg: dict) -> str:
    """``bce-w3.0``, ``focal-g2.0-a0.25-nvalid``."""
    params = loss_params(loss_cfg)
    return "-".join([loss_cfg["name"], *(f"{_LOSS_ABBREV[k]}{v}" for k, v in params.items())])


# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def steps_per_epoch(n_train: int, batch_size: int) -> int:
    """Optimizer steps of one epoch over ``n_train`` samples, with the training DataLoader
    of ``run``: the last incomplete batch is dropped, unless it is the only one."""
    return n_train // batch_size if n_train > batch_size else 1


def num_epochs(train_cfg: dict, n_train: int) -> int:
    """Epochs of a run on ``n_train`` training samples: ``train.epochs``, raised if needed
    so that the run makes at least ``train.min_steps`` optimizer steps (``null``: no
    minimum)."""
    epochs = train_cfg["epochs"]
    min_steps = train_cfg["min_steps"]
    if min_steps:
        steps = steps_per_epoch(n_train, train_cfg["batch_size"])
        epochs = max(epochs, math.ceil(min_steps / steps))
    return epochs


def build_scheduler(
    optimizer: torch.optim.Optimizer, name: str, total_steps: int
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Learning-rate schedule, stepped after every optimizer step. ``cosine``: from the
    initial lr down to 0 at ``total_steps``, ``lr_k = lr * (1 + cos(pi k / total)) / 2``;
    ``none``: constant (returns ``None``)."""
    if name == "none":
        return None
    if name != "cosine":
        raise ValueError(f"unknown scheduler {name!r}, expected one of {SCHEDULERS}")
    total = max(1, total_steps)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: 0.5 * (1.0 + math.cos(math.pi * min(k, total) / total)))


def build_datasets(cfg: dict, dry_run: bool = False) -> tuple[Dataset, Dataset, bool]:
    """Train and validation datasets, and whether they are fake."""
    d = cfg["data"]
    data_dir = resolve_path(d["dir"])
    fake = d["fake"] or (dry_run and not (data_dir / "train_x.npy").exists())
    if fake:
        n_train = max(1, round(d["fraction"] * d["fake_n"]))
        train = FakeDataset(n=n_train, seed=0, augment_d4=d["augment_d4"])
        val = FakeDataset(n=max(1, d["fake_n"] // 2), seed=1)
        return train, val, True
    train = NDWSDataset(data_dir, "train", fraction=d["fraction"], augment_d4=d["augment_d4"],
                        seed=cfg["seed"], in_memory=d["in_memory"])
    val = NDWSDataset(data_dir, "val", in_memory=d["in_memory"])
    return train, val, False


def make_run_dir(cfg: dict, dry_run: bool = False) -> tuple[str, Path]:
    """Run name and a new folder ``<out.dir>/<run_name>`` (suffixed if it exists)."""
    name = cfg["run_name"]
    if name is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = (f"{cfg['name']}_{loss_tag(cfg['loss'])}_f{cfg['data']['fraction']}"
                f"_s{cfg['seed']}_{stamp}")
    if dry_run:
        name = f"dryrun_{name}"
    out = resolve_path(cfg["out"]["dir"])
    run_dir, k = out / name, 1
    while run_dir.exists():
        k += 1
        run_dir = out / f"{name}_{k}"
    run_dir.mkdir(parents=True)
    return run_dir.name, run_dir


# --------------------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------------------


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float | None = None,
    max_batches: int | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> float:
    """One pass over ``loader``; returns the mean training loss. ``scheduler`` is stepped
    after every optimizer step."""
    model.train()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y, valid = (batch[k].to(device, non_blocking=True) for k in ("x", "y", "valid"))
        loss = loss_fn(model(x), y, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at batch {i}: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, torch.Tensor]:
    """Logits and targets over ``loader``, on CPU: ``logit``, ``y``, ``valid``, ``prev``
    (day-J fire) and ``prev_valid``, each (N, H, W)."""
    model.eval()
    out: dict[str, list] = {k: [] for k in ("logit", "y", "valid", "prev", "prev_valid")}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logit = model(batch["x"].to(device, non_blocking=True))
        out["logit"].append(logit[:, 0].float().cpu())
        out["y"].append(batch["y"])
        out["valid"].append(batch["valid"])
        out["prev"].append(batch["x"][:, PREV_FIRE_IDX])
        out["prev_valid"].append(batch["prev_valid"])
    return {k: torch.cat(v) for k, v in out.items()}


def evaluate(pred: dict[str, torch.Tensor], loss_fn, threshold: float | None = None) -> dict:
    """Loss and metrics of predictions. ``threshold=None``: the F1-optimal threshold on
    these predictions (to be used on the validation split only)."""
    if threshold is None:
        threshold = best_threshold(torch.sigmoid(pred["logit"]), pred["y"], pred["valid"])
    metrics = compute_metrics(
        pred["logit"], pred["y"], mask=pred["valid"], prev_fire=pred["prev"],
        threshold=threshold, prev_valid=pred["prev_valid"],
    )
    metrics["loss"] = float(loss_fn(pred["logit"], pred["y"], pred["valid"]))
    metrics["threshold"] = threshold
    return metrics


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_metrics_row(path: Path, row: dict) -> None:
    """Append ``row`` to the results CSV, writing the header if the file is new. Refuses a
    file whose header differs from ``CSV_COLUMNS`` (it would mix columns)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != CSV_COLUMNS:
            raise ValueError(f"{path} has columns {header}, expected {CSV_COLUMNS}")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _fmt(value):
    return round(value, 6) if isinstance(value, float) else value


def results_row(
    cfg: dict, run_name: str, n_params: int, best_epoch: int, split: str, metrics: dict
) -> dict:
    """One line of the results CSV (``CSV_COLUMNS``) from the run config and the output of
    ``evaluate`` on ``split``. Shared with ``evaluate.py`` (test split)."""
    m = cfg["model"]
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "model": m["name"],
        "seed": cfg["seed"],
        "fraction": cfg["data"]["fraction"],
        "augment_d4": cfg["data"]["augment_d4"],
        "K": m["K"],
        "extinction": m["extinction"],
        "spot_ignition": m["spot_ignition"],
        "loss": loss_tag(cfg["loss"]),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "split": split,
        "threshold": metrics["threshold"],
        "auc_pr": metrics["auc_pr"],
        "f1": metrics["f1"],
        "iou": metrics["iou"],
        "ece": metrics["ece"],
        "auc_pr_changed": metrics["changed_auc_pr"],
        "f1_changed": metrics["changed_f1"],
        "iou_changed": metrics["changed_iou"],
        "auc_pr_ignition": metrics["ignition_auc_pr"],
        "brier": metrics["brier"],
        "mean_prob": metrics["mean_prob"],
        "fire_rate": metrics["fire_rate"],
    }
    return {k: _fmt(v) for k, v in row.items()}


# --------------------------------------------------------------------------------------
# Finished runs (--skip-done)
# --------------------------------------------------------------------------------------

# Config keys that do not change the results of a run: ignored when looking for a finished
# run, so that a run done on one machine (paths, device, workers) is found on another.
RESULT_INDEPENDENT_KEYS = [
    ("run_name",), ("data", "dir"), ("data", "in_memory"), ("train", "device"),
    ("train", "num_workers"), ("out", "dir"), ("out", "metrics_csv"),
]


def comparable_config(cfg: dict) -> dict:
    """Copy of ``cfg`` without ``RESULT_INDEPENDENT_KEYS``."""
    out = copy.deepcopy(cfg)
    for *parents, leaf in RESULT_INDEPENDENT_KEYS:
        d = out
        for p in parents:
            d = d.get(p, {})
        d.pop(leaf, None)
    return out


def find_finished_run(cfg: dict) -> dict | None:
    """The results row (``out.metrics_csv``, split ``val``) of a finished run with the
    same config as ``cfg`` up to ``RESULT_INDEPENDENT_KEYS``, or ``None``.

    A run is finished when its line is in the metrics CSV (written at the very end of
    ``run``) **and** its folder ``<out.dir>/<run_name>/config.yaml`` matches ``cfg``: an
    interrupted run (folder without CSV line) is not finished, and a CSV line whose folder
    is missing cannot be matched. With several matches, the last line of the CSV wins."""
    csv_path = resolve_path(cfg["out"]["metrics_csv"])
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == "val"]
    out_dir = resolve_path(cfg["out"]["dir"])
    target = comparable_config(cfg)
    for row in reversed(rows):
        path = out_dir / row["run_name"] / "config.yaml"
        if path.exists() and comparable_config(load_yaml(path)) == target:
            return row
    return None


# --------------------------------------------------------------------------------------
# Part of a sweep (--only) and time budget (--max-hours)
# --------------------------------------------------------------------------------------

# Clock of the time budget (replaced in the tests).
_clock = time.monotonic


def parse_only(items: list[str]) -> list[tuple[list[str], list]]:
    """``["data.fraction=0.1,0.25", "model.name=equi"]`` ->
    ``[(["data", "fraction"], [0.1, 0.25]), (["model", "name"], ["equi"])]``."""
    out = []
    for item in items:
        key, sep, values = item.partition("=")
        if not sep or not key.strip() or not values.strip():
            raise ValueError(f"--only must be KEY=VALUE[,VALUE...], got {item!r}")
        out.append((key.strip().split("."), [_parse_value(v.strip())
                                             for v in values.split(",")]))
    return out


def _get(cfg: dict, path: list[str]):
    value = cfg
    for p in path:
        if not isinstance(value, dict) or p not in value:
            raise KeyError(f"unknown config key {'.'.join(path)!r} in --only")
        value = value[p]
    return value


def select_runs(cfgs: list[dict], only: list[tuple[list[str], list]]) -> list[dict]:
    """The configs whose value of every ``--only`` key is one of the listed values (in
    the order of ``cfgs``). An unknown key is an error (typo guard)."""
    return [c for c in cfgs if all(_get(c, path) in values for path, values in only)]


# --------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------


def run(cfg: dict, dry_run: bool = False) -> dict:
    """Train (if the model has parameters), select the best epoch on the validation AUC-PR,
    write the outputs; returns the results row (``CSV_COLUMNS``)."""
    if dry_run:
        cfg = merge(cfg, {"train": {"epochs": 1, "min_steps": None, "device": "cpu",
                                    "num_workers": 0}})
    max_train = DRY_RUN_TRAIN_BATCHES if dry_run else None
    max_val = DRY_RUN_VAL_BATCHES if dry_run else None
    t = cfg["train"]

    seed_everything(cfg["seed"])
    device = resolve_device(t["device"])
    train_ds, val_ds, fake = build_datasets(cfg, dry_run)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params > 0 and t["epochs"] < 1:
        raise ValueError(f"train.epochs must be >= 1, got {t['epochs']}")
    epochs = num_epochs(t, len(train_ds))
    batches = steps_per_epoch(len(train_ds), t["batch_size"])
    if max_train is not None:
        batches = min(batches, max_train)
    loss_fn = build_loss(cfg)
    run_name, run_dir = make_run_dir(cfg, dry_run)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    loader_kw = {
        "batch_size": t["batch_size"],
        "num_workers": t["num_workers"],
        "pin_memory": device.type == "cuda",
        "persistent_workers": t["num_workers"] > 0,
    }
    train_loader = DataLoader(  # drop_last: same rule as steps_per_epoch
        train_ds, shuffle=True, drop_last=len(train_ds) > t["batch_size"],
        generator=torch.Generator().manual_seed(cfg["seed"]), **loader_kw,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    print(f"run {run_name}\n  model {cfg['model']['name']} ({n_params:,} parameters), "
          f"loss {loss_tag(cfg['loss'])}, device {device}\n  train {len(train_ds)} samples, "
          f"val {len(val_ds)}{' (fake data)' if fake else ''} -> {run_dir}")
    if n_params > 0:
        print(f"  {epochs} epochs x {batches} steps = {epochs * batches} steps, "
              f"lr {t['lr']:g}, scheduler {t['scheduler']}")

    ckpt = {"config": cfg, "run_name": run_name}
    if n_params == 0:
        if hasattr(model, "fit"):
            print("  no trainable parameter: fitted in closed form on the train split")
            model.fit(DataLoader(train_ds, shuffle=False, **loader_kw), max_train)
        else:
            print("  no trainable parameter: evaluation only")
        best = evaluate(predict(model, val_loader, device, max_val), loss_fn)
        best_epoch = 0
        torch.save({**ckpt, "model": model.state_dict(), "epoch": 0, "val": best},
                   run_dir / "best.pt")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"],
                                      weight_decay=t["weight_decay"])
        scheduler = build_scheduler(optimizer, t["scheduler"], epochs * batches)
        ckpt["epochs"] = epochs
        history: list[dict] = []
        best, best_epoch = None, 0
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]  # at the first step of the epoch
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device,
                                         t["grad_clip"], max_train, scheduler)
            val = evaluate(predict(model, val_loader, device, max_val), loss_fn)
            elapsed = time.perf_counter() - t0
            improved = best is None or val["auc_pr"] > best["auc_pr"]
            history.append({"epoch": epoch, "lr": lr, "train_loss": train_loss,
                            **{f"val_{k}": v for k, v in val.items()}, "time_s": elapsed})
            _write_csv(run_dir / "history.csv", [{k: _fmt(v) for k, v in r.items()}
                                                  for r in history])
            print(f"  epoch {epoch:3d}/{epochs}  lr {lr:.2e}  train {train_loss:.4f}  "
                  f"val {val['loss']:.4f}  auc_pr {val['auc_pr']:.4f}  "
                  f"ignition {val['ignition_auc_pr']:.4f}  "
                  f"f1 {val['f1']:.3f} @ {val['threshold']:.3f}  "
                  f"{elapsed:.0f}s{'  *' if improved else ''}")
            if improved:
                best, best_epoch = val, epoch
                torch.save({**ckpt, "model": model.state_dict(), "epoch": epoch, "val": val},
                           run_dir / "best.pt")

    row = results_row(cfg, run_name, n_params, best_epoch, "val", best)
    print(f"  best epoch {best_epoch}: auc_pr {row['auc_pr']}, f1 {row['f1']}, "
          f"iou {row['iou']}, ignition auc_pr {row['auc_pr_ignition']}")
    if not dry_run:
        append_metrics_row(resolve_path(cfg["out"]["metrics_csv"]), row)
    return row


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description="Train and validate a model (see module doc).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=str, help="config file (overrides configs/base.yaml)")
    src.add_argument("--ablation", type=str, help="ablation file: configs x variants x grid")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="dotted config key, e.g. train.lr=1e-4 (repeatable)")
    p.add_argument("--dry-run", action="store_true",
                   help="2 training batches, 1 validation batch, CPU, no metrics CSV")
    p.add_argument("--skip-done", action="store_true",
                   help="skip the runs already finished (same config, line in the metrics "
                        "CSV): resumes an interrupted ablation")
    p.add_argument("--only", action="append", default=[], metavar="KEY=V1[,V2...]",
                   help="keep the runs whose dotted config key takes one of the values, "
                        "e.g. data.fraction=0.1,0.25 or model.name=equi (repeatable: all "
                        "must hold)")
    p.add_argument("--max-hours", type=float, default=None,
                   help="start no new run after this many hours (the running one "
                        "finishes): set it to the session limit minus the longest run")
    args = p.parse_args(argv)
    if args.skip_done and args.dry_run:
        p.error("--skip-done has no effect with --dry-run (it writes no metrics CSV)")
    start = _clock()

    cli = parse_overrides(args.override)
    if args.config is not None:
        runs = [(_cli_path(args.config), {})]
    else:
        runs = expand_ablation(load_yaml(_cli_path(args.ablation)))
    # Build every config before the first run: a typo fails now, not after hours.
    cfgs = [build_config(c, dotted_to_nested(flat), cli) for c, flat in runs]
    if args.only:
        n_all = len(cfgs)
        cfgs = select_runs(cfgs, parse_only(args.only))
        print(f"--only: {len(cfgs)}/{n_all} runs kept")
        if not cfgs:
            p.error("--only keeps no run")

    done = [find_finished_run(cfg) if args.skip_done else None for cfg in cfgs]
    if args.skip_done:
        n_done = sum(d is not None for d in done)
        print(f"--skip-done: {n_done}/{len(cfgs)} runs already finished, "
              f"{len(cfgs) - n_done} to run")

    rows = []
    for i, (cfg, row) in enumerate(zip(cfgs, done, strict=True), 1):
        if len(cfgs) > 1:
            print(f"\n=== run {i}/{len(cfgs)} ===")
        if row is not None:
            print(f"skipped: finished as {row['run_name']} (auc_pr {row['auc_pr']})")
            rows.append(row)
            continue
        hours = (_clock() - start) / 3600.0
        if args.max_hours is not None and hours >= args.max_hours:
            left = sum(d is None for d in done[i - 1:])
            print(f"--max-hours: {hours:.2f} h elapsed (budget {args.max_hours} h), "
                  f"stopping; {left} runs left (resume with --skip-done)")
            break
        rows.append(run(cfg, dry_run=args.dry_run))
    return rows


if __name__ == "__main__":
    main()
