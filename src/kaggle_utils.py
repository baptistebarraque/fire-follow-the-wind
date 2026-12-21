"""Helpers of the Kaggle notebooks (``scripts/kaggle_prepare.ipynb``,
``scripts/kaggle_train.ipynb``): run the ablation on a Kaggle GPU, version after version.

A Kaggle session lasts at most 12 hours and only ``/kaggle/working`` is kept, as the
output of the saved version. The sweep state is ``metrics.csv`` plus the ``runs/`` folder
(``train.py --skip-done`` needs both). Each version of the training notebook:

1. finds the processed data among its inputs (``find_processed_dir``);
2. restores the state of the previous versions, attached as inputs, into
   ``/kaggle/working`` (``find_states``, ``restore_state``): the rows of every
   ``metrics.csv`` are merged and the folders of the finished runs are copied;
3. runs ``train.py --skip-done`` (or ``evaluate.py``) through ``run_command``, which kills
   it at a hard deadline so that the session ends, and its output is saved, before the
   12-hour limit (past it, Kaggle uploads the output on a best-effort basis only);
4. removes the folders of the runs cut off by the deadline (``remove_unfinished_runs``).

Nothing here depends on Kaggle: paths are arguments, and the tests run it locally.
"""

from __future__ import annotations

import codecs
import csv
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from src.constants import NORM_STATS_FILE
from src.dataset import subset_size
from src.train import (
    CSV_COLUMNS,
    build_config,
    dotted_to_nested,
    expand_ablation,
    find_finished_run,
    load_yaml,
    num_epochs,
    parse_overrides,
    resolve_path,
)

METRICS_CSV = "metrics.csv"
RUNS_DIR = "runs"


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def run_command(
    cmd: Sequence[str | Path],
    cwd: str | Path | None = None,
    log_path: str | Path | None = None,
    deadline: float | None = None,
) -> tuple[int, bool]:
    """Run ``cmd``, stream its output (stdout and stderr) to this process and to
    ``log_path`` (appended), and kill it at ``deadline`` (a ``time.time()`` value).

    Output is copied as it comes, carriage returns included, so that progress bars render
    in a notebook. Returns ``(return code, killed at the deadline)``."""
    cmd = [str(c) for c in cmd]
    print("$ " + " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    killed = threading.Event()

    def kill() -> None:
        killed.set()
        proc.kill()

    timer = None
    if deadline is not None:
        timer = threading.Timer(max(0.0, deadline - time.time()), kill)
        timer.daemon = True
        timer.start()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    log = open(log_path, "ab") if log_path is not None else None  # noqa: SIM115
    def emit(data: bytes) -> None:
        sys.stdout.write(decoder.decode(data))
        sys.stdout.flush()
        if log is not None:
            log.write(data)
            log.flush()

    try:
        while chunk := proc.stdout.read1(1 << 16):
            emit(chunk)
        code = proc.wait()
        if killed.is_set():
            emit(f"\n[killed at the deadline, return code {code}]\n".encode())
    finally:
        if timer is not None:
            timer.cancel()
        if log is not None:
            log.close()
    return code, killed.is_set()


def override_args(overrides: dict[str, object]) -> list[str]:
    """``{"data.dir": "/x", "train.num_workers": 4}`` ->
    ``["--override", "data.dir=/x", "--override", "train.num_workers=4"]``. Booleans and
    ``None`` are written in YAML (``true``, ``false``, ``null``)."""
    args = []
    for key, value in overrides.items():
        if value is None:
            text = "null"
        elif isinstance(value, bool):
            text = str(value).lower()
        else:
            text = str(value)
        args += ["--override", f"{key}={text}"]
    return args


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


def find_processed_dir(root: str | Path) -> Path:
    """The folder under ``root`` that holds the processed data (``norm_stats.json`` and
    ``train_x.npy``, written by ``prepare_data.py``). Several candidates are an error: the
    notebook would not know which one to use."""
    found = sorted({p.parent for p in Path(root).rglob(NORM_STATS_FILE)
                    if (p.parent / "train_x.npy").exists()})
    if not found:
        raise FileNotFoundError(
            f"no processed data under {root} (a folder with {NORM_STATS_FILE} and "
            "train_x.npy): attach the output of kaggle_prepare.ipynb")
    if len(found) > 1:
        raise RuntimeError(f"several processed data folders under {root}: {found}")
    return found[0]


def find_states(root: str | Path) -> list[Path]:
    """Folders under ``root`` holding a sweep state: a ``metrics.csv`` file, usually next
    to a ``runs/`` folder (outputs of the previous versions, or a dataset made from them)."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.parent for p in root.rglob(METRICS_CSV) if p.is_file())


# --------------------------------------------------------------------------------------
# Sweep state
# --------------------------------------------------------------------------------------


def read_metrics(path: str | Path) -> list[dict]:
    """Rows of a metrics CSV; refuses a header other than ``train.CSV_COLUMNS``."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(f"{path} has columns {reader.fieldnames}, "
                             f"expected {CSV_COLUMNS}")
        return list(reader)


def write_metrics(path: str | Path, rows: list[dict]) -> None:
    """Write ``rows`` to a metrics CSV, through a temporary file (never half-written)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def restore_state(sources: Sequence[str | Path], work_dir: str | Path) -> dict[str, int]:
    """Merge the sweep states of ``sources`` into ``work_dir`` (``metrics.csv`` and
    ``runs/``), keeping what ``work_dir`` already holds.

    Rows are deduplicated on ``(run_name, split)``, the first one kept (``work_dir``
    first, then ``sources`` in order). A run folder is copied when a row names it and it
    is not in ``work_dir`` yet: the folders of unfinished runs (no row) are left behind.

    Returns ``{"rows": total rows, "new_rows": rows added, "copied_runs": folders copied,
    "missing_runs": rows whose folder was found nowhere}``."""
    work_dir = Path(work_dir)
    dest_csv, dest_runs = work_dir / METRICS_CSV, work_dir / RUNS_DIR
    rows = read_metrics(dest_csv) if dest_csv.exists() else []
    n_before = len(rows)
    seen = {(r["run_name"], r["split"]) for r in rows}
    copied = 0
    for src in map(Path, sources):
        if src.resolve() == work_dir.resolve():
            continue
        for row in read_metrics(src / METRICS_CSV):
            key = (row["run_name"], row["split"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
            src_run, dest_run = src / RUNS_DIR / row["run_name"], dest_runs / row["run_name"]
            if src_run.is_dir() and not dest_run.exists():
                shutil.copytree(src_run, dest_run)
                copied += 1
    write_metrics(dest_csv, rows)
    missing = sum(not (dest_runs / name).is_dir() for name in {r["run_name"] for r in rows})
    return {"rows": len(rows), "new_rows": len(rows) - n_before, "copied_runs": copied,
            "missing_runs": missing}


def remove_unfinished_runs(work_dir: str | Path) -> list[str]:
    """Delete the folders of ``work_dir/runs`` that no row of ``work_dir/metrics.csv``
    names: runs cut off by a deadline, which ``--skip-done`` would start again from epoch 1
    anyway. Returns the names removed."""
    work_dir = Path(work_dir)
    runs_dir = work_dir / RUNS_DIR
    if not runs_dir.is_dir():
        return []
    csv_path = work_dir / METRICS_CSV
    names = {r["run_name"] for r in read_metrics(csv_path)} if csv_path.exists() else set()
    removed = []
    for path in sorted(runs_dir.iterdir()):
        if path.is_dir() and path.name not in names:
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


def ablation_runs(ablation: str | Path, override_items: Sequence[str] = ()) -> list[dict]:
    """Configs of every run of an ablation file, in the order of ``train.py``.
    ``override_items`` are ``KEY=VALUE`` strings, as given to ``train.py --override``."""
    cli = parse_overrides(list(override_items))
    runs = expand_ablation(load_yaml(resolve_path(ablation)))
    return [build_config(c, dotted_to_nested(flat), cli) for c, flat in runs]


def ablation_config_files(ablation: str | Path) -> list[Path]:
    """Config files listed by an ablation file."""
    return [resolve_path(c) for c in load_yaml(resolve_path(ablation)).get("configs") or []]


def ablation_status(ablation: str | Path, override_items: Sequence[str] = ()) -> list[tuple]:
    """``[(config, finished row or None), ...]`` for every run of an ablation file, with
    the rule of ``train.py --skip-done`` (``out.dir`` and ``out.metrics_csv``, set through
    ``override_items``, say where to look)."""
    return [(cfg, find_finished_run(cfg)) for cfg in ablation_runs(ablation, override_items)]


def format_status(status: list[tuple]) -> str:
    """Table of finished runs: one line per fraction, one column per config name, cells
    ``done/total`` over the seeds."""
    names = list(dict.fromkeys(cfg["name"] for cfg, _ in status))
    fractions = sorted({cfg["data"]["fraction"] for cfg, _ in status})
    count: dict[tuple, list[int]] = {}
    for cfg, row in status:
        c = count.setdefault((cfg["data"]["fraction"], cfg["name"]), [0, 0])
        c[0] += row is not None
        c[1] += 1
    width = max(len(n) for n in names) + 2
    lines = ["fraction" + "".join(n.rjust(width) for n in names)]
    for f in fractions:
        cells = [f"{count[(f, n)][0]}/{count[(f, n)][1]}" if (f, n) in count else "-"
                 for n in names]
        lines.append(f"{f:<8}" + "".join(c.rjust(width) for c in cells))
    done = sum(row is not None for _, row in status)
    lines.append(f"finished: {done}/{len(status)} runs")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------------------


def epoch_seconds(run_dir: str | Path) -> float:
    """Mean ``time_s`` (training + validation) over the epochs of ``history.csv``."""
    with open(Path(run_dir) / "history.csv", newline="", encoding="utf-8") as f:
        times = [float(r["time_s"]) for r in csv.DictReader(f)]
    if not times:
        raise ValueError(f"empty history in {run_dir}")
    return sum(times) / len(times)


def estimate_run_hours(epoch_s: float, overhead_s: float, fraction: float, epochs: int,
                       n_train: int, n_val: int) -> float:
    """Hours of one run at ``fraction``, from one epoch measured at fraction 1.

    The training part scales with the fraction, the validation part does not. Validation
    samples are counted as training samples (they cost less: no backward pass), so the
    estimate errs on the long side."""
    share = (fraction * n_train + n_val) / (n_train + n_val)
    return (overhead_s + epochs * epoch_s * share) / 3600.0


def plan_sessions(run_hours: Sequence[float], max_hours: float) -> list[list[int]]:
    """Split the runs, in order, into sessions as ``train.py --max-hours`` does: a run
    starts if the session has used less than ``max_hours``. Returns the run indices of
    each session."""
    sessions: list[list[int]] = []
    t = None
    for i, h in enumerate(run_hours):
        if t is None or t >= max_hours:
            sessions.append([])
            t = 0.0
        sessions[-1].append(i)
        t += h
    return sessions


def benchmark_plan(measures: dict[str, dict], ablation: str | Path, n_train: int,
                   n_val: int, hard_stop_hours: float, setup_hours: float = 0.25) -> str:
    """Time plan of an ablation from a benchmark.

    ``measures``: ``{config name: {"epoch_s": ..., "overhead_s": ...}}`` measured at
    fraction 1 (one epoch per model). The fractions and seeds come from the ablation file,
    the epochs of each run from ``train.num_epochs`` (``train.epochs`` raised by
    ``train.min_steps`` on small fractions). Gives the epochs per fraction, the hours per
    run and per model, the longest run, the ``MAX_HOURS`` that leaves the longest run room
    to end before ``hard_stop_hours``, and the number of sessions (notebook versions) the
    sweep needs."""
    cfgs = ablation_runs(ablation)
    hours, epochs = [], {}
    for cfg in cfgs:
        m = measures[cfg["name"]]
        fraction = cfg["data"]["fraction"]
        n_epochs = num_epochs(cfg["train"], subset_size(n_train, fraction))
        epochs[(cfg["name"], fraction)] = n_epochs
        hours.append(estimate_run_hours(m["epoch_s"], m["overhead_s"], fraction, n_epochs,
                                        n_train, n_val))
    fractions = sorted({cfg["data"]["fraction"] for cfg in cfgs})
    per_fraction = {f: sorted({e for (_, g), e in epochs.items() if g == f}) for f in fractions}
    lines = ["epochs per run: " + ", ".join(
                 f"f={f}: {'/'.join(map(str, e))}" for f, e in per_fraction.items()),
             "hours per run (seed count in the sweep: "
             f"{len({cfg['seed'] for cfg in cfgs})})",
             "model".ljust(16) + "epoch_s".rjust(9) + "".join(f"f={f}".rjust(9)
                                                              for f in fractions)]
    for name, m in measures.items():
        per_f = {}
        for cfg, h in zip(cfgs, hours, strict=True):
            if cfg["name"] == name:
                per_f[cfg["data"]["fraction"]] = h
        lines.append(name.ljust(16) + f"{m['epoch_s']:9.1f}"
                     + "".join(f"{per_f.get(f, float('nan')):9.2f}" for f in fractions))
    longest = max(hours)
    max_hours = max(0.5, hard_stop_hours - setup_hours - 1.1 * longest)
    sessions = plan_sessions(hours, max_hours)
    lines += [
        f"sweep: {len(hours)} runs, {sum(hours):.1f} h of GPU",
        f"longest run: {longest:.2f} h",
        f"MAX_HOURS = {max_hours:.1f} (hard stop {hard_stop_hours} h, setup "
        f"{setup_hours} h, longest run + 10 %)",
        f"sessions needed with this MAX_HOURS: {len(sessions)}",
    ]
    for k, idx in enumerate(sessions, 1):
        span = sorted({cfgs[i]["data"]["fraction"] for i in idx})
        lines.append(f"  session {k}: {len(idx)} runs, {sum(hours[i] for i in idx):.1f} h, "
                     f"fractions {span}")
    return "\n".join(lines)

