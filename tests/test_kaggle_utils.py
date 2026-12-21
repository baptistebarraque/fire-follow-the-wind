"""Tests of the Kaggle notebook helpers: restore of the sweep state across versions,
cleanup of cut-off runs, hard deadline, and the benchmark time plan."""

from __future__ import annotations

import sys
import time

import pytest

from src.kaggle_utils import (
    ablation_status,
    benchmark_plan,
    estimate_run_hours,
    find_processed_dir,
    find_states,
    format_status,
    override_args,
    plan_sessions,
    read_metrics,
    remove_unfinished_runs,
    restore_state,
    run_command,
    write_metrics,
)
from src.train import CSV_COLUMNS, ROOT

ABLATION = ROOT / "configs" / "ablation.yaml"


def _row(run_name: str, split: str = "val", **values) -> dict:
    row = dict.fromkeys(CSV_COLUMNS, "")
    return {**row, "run_name": run_name, "split": split, **values}


def _state(root, names, unfinished=()):
    """A sweep state: metrics.csv with a row per name, and a folder per name (plus the
    folders of unfinished runs, without a row)."""
    write_metrics(root / "metrics.csv", [_row(n) for n in names])
    for n in [*names, *unfinished]:
        (root / "runs" / n).mkdir(parents=True)
        (root / "runs" / n / "config.yaml").write_text(n, encoding="utf-8")
    return root


# ---- inputs ----------------------------------------------------------------------------


def test_find_processed_dir(tmp_path) -> None:
    data = tmp_path / "prepare-notebook" / "processed"
    data.mkdir(parents=True)
    (data / "norm_stats.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        find_processed_dir(tmp_path)  # no train_x.npy yet
    (data / "train_x.npy").write_bytes(b"")
    assert find_processed_dir(tmp_path) == data


def test_find_states_ignores_other_csv(tmp_path) -> None:
    _state(tmp_path / "v1", ["a"])
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "benchmark_metrics.csv").write_text("x", encoding="utf-8")
    assert find_states(tmp_path) == [tmp_path / "v1"]
    assert find_states(tmp_path / "missing") == []


# ---- sweep state -----------------------------------------------------------------------


def test_restore_merges_rows_and_copies_finished_runs(tmp_path) -> None:
    v1 = _state(tmp_path / "v1", ["a", "b"], unfinished=["cut"])
    v2 = _state(tmp_path / "v2", ["b", "c"])
    work = tmp_path / "work"
    info = restore_state([v1, v2], work)
    assert info == {"rows": 3, "new_rows": 3, "copied_runs": 3, "missing_runs": 0}
    assert [r["run_name"] for r in read_metrics(work / "metrics.csv")] == ["a", "b", "c"]
    assert sorted(p.name for p in (work / "runs").iterdir()) == ["a", "b", "c"]
    # Restoring again adds nothing.
    again = restore_state([v1, v2], work)
    assert again["new_rows"] == 0 and again["copied_runs"] == 0


def test_restore_counts_rows_without_folder(tmp_path) -> None:
    src = tmp_path / "src"
    write_metrics(src / "metrics.csv", [_row("lost")])
    info = restore_state([src], tmp_path / "work")
    assert info["rows"] == 1 and info["missing_runs"] == 1


def test_restore_refuses_other_columns(tmp_path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "metrics.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        restore_state([src], tmp_path / "work")


def test_remove_unfinished_runs(tmp_path) -> None:
    _state(tmp_path, ["done"], unfinished=["cut"])
    assert remove_unfinished_runs(tmp_path) == ["cut"]
    assert [p.name for p in (tmp_path / "runs").iterdir()] == ["done"]
    assert remove_unfinished_runs(tmp_path / "nothing") == []


def test_ablation_status_follows_skip_done(tmp_path) -> None:
    items = [f"out.dir={tmp_path / 'runs'}", f"out.metrics_csv={tmp_path / 'metrics.csv'}"]
    status = ablation_status(ABLATION, items)
    assert len(status) == 45 and all(row is None for _, row in status)
    table = format_status(status)
    assert "0/3" in table and "finished: 0/45 runs" in table


# ---- commands --------------------------------------------------------------------------


def test_run_command_streams_and_logs(tmp_path, capsys) -> None:
    log = tmp_path / "log.txt"
    code, killed = run_command([sys.executable, "-c", "print('héllo')"], log_path=log)
    assert (code, killed) == (0, False)
    assert "héllo" in capsys.readouterr().out
    assert "héllo" in log.read_text(encoding="utf-8")


def test_run_command_is_killed_at_the_deadline() -> None:
    t0 = time.time()
    code, killed = run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                               deadline=time.time() + 1.0)
    assert killed and code != 0
    assert time.time() - t0 < 20


def test_override_args() -> None:
    assert override_args({"data.in_memory": True, "train.num_workers": 4}) == [
        "--override", "data.in_memory=true", "--override", "train.num_workers=4"]
    # None must reach train.py as YAML null, not as the string "None".
    assert override_args({"train.min_steps": None}) == ["--override", "train.min_steps=null"]


# ---- benchmark -------------------------------------------------------------------------


def test_estimate_run_hours() -> None:
    full = estimate_run_hours(60.0, 0.0, 1.0, epochs=30, n_train=900, n_val=100)
    assert full == pytest.approx(0.5)
    small = estimate_run_hours(60.0, 0.0, 0.1, epochs=30, n_train=900, n_val=100)
    assert small == pytest.approx(0.5 * (90 + 100) / 1000)  # validation does not shrink


def test_plan_sessions() -> None:
    assert plan_sessions([1, 1, 1, 1, 1], max_hours=2) == [[0, 1], [2, 3], [4]]
    assert plan_sessions([3, 1], max_hours=2) == [[0], [1]]


def test_benchmark_plan() -> None:
    names = ["unet", "unet_d4", "equi", "unet_huygens", "equi_huygens"]
    measures = {n: {"epoch_s": 60.0, "overhead_s": 30.0} for n in names}
    text = benchmark_plan(measures, ABLATION, n_train=14979, n_val=1877, hard_stop_hours=11.5)
    assert "sweep: 45 runs" in text and "MAX_HOURS" in text and "session 1" in text
    # Epochs raised by train.min_steps on the 10 % fraction.
    assert "epochs per run: f=0.1: 76, f=0.25: 30, f=1.0: 30" in text
