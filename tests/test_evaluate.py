"""Tests of the evaluation script: test metrics at the validation threshold, and the D4
equivariance test (exact for the equivariant models, not for the U-Net)."""

from __future__ import annotations

import csv
import shutil

import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import FakeDataset
from src.evaluate import (
    EQ_COLUMNS,
    equivariance_test,
    evaluate_run,
    expand_runs,
    main,
)
from src.models import build_model
from src.train import CSV_COLUMNS, ROOT, build_config, merge, run

CONFIGS = ROOT / "configs"


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _trained_run(tmp_path, **sections) -> dict:
    """A tiny run on fake data, outputs in tmp_path; returns its validation row."""
    cfg = build_config(CONFIGS / "dummy.yaml", {
        "data": {"fake_n": 16},
        "train": {"epochs": 1, "batch_size": 4, "num_workers": 0, "device": "cpu"},
        "out": {"dir": str(tmp_path / "runs"), "metrics_csv": str(tmp_path / "metrics.csv")},
    })
    return run(merge(cfg, sections))


def _loader(n: int = 4) -> DataLoader:
    return DataLoader(FakeDataset(n=n, seed=3), batch_size=2)


# ---- test metrics ----------------------------------------------------------------------


def test_val_split_reproduces_the_training_row(tmp_path) -> None:
    row = _trained_run(tmp_path)
    again = evaluate_run(tmp_path / "runs" / row["run_name"], split="val",
                         device=torch.device("cpu"))
    assert set(again) == set(CSV_COLUMNS) and again["split"] == "val"
    for key in ("threshold", "auc_pr", "f1", "auc_pr_ignition", "brier"):
        assert again[key] == pytest.approx(row[key], abs=1e-6)


def test_test_split_uses_the_validation_threshold(tmp_path) -> None:
    row = _trained_run(tmp_path)
    test = evaluate_run(tmp_path / "runs" / row["run_name"], split="test",
                        device=torch.device("cpu"))
    assert test["split"] == "test"
    assert test["threshold"] == pytest.approx(row["threshold"], abs=1e-6)
    assert test["best_epoch"] == row["best_epoch"]
    assert 0.0 <= test["auc_pr"] <= 1.0


def test_main_writes_test_and_equivariance_csv(tmp_path) -> None:
    row = _trained_run(tmp_path)
    out, eq_out = tmp_path / "test.csv", tmp_path / "eq.csv"
    pattern = str(tmp_path / "runs" / "*")
    res = main([pattern, "--equivariance-test", "--device", "cpu",
                "--out", str(out), "--eq-out", str(eq_out)])
    assert len(res["metrics"]) == len(res["equivariance"]) == 1
    rows = _read_csv(out)
    assert list(rows[0]) == CSV_COLUMNS
    assert rows[0]["run_name"] == row["run_name"] and rows[0]["split"] == "test"
    eq = _read_csv(eq_out)
    assert list(eq[0]) == EQ_COLUMNS and int(eq[0]["n_samples"]) == 8


def test_override_changes_the_stored_data_dir(tmp_path, fake_ndws) -> None:
    # A run trained on another machine keeps that machine's data path: --override fixes it.
    machine_a = tmp_path / "machine_a"
    shutil.copytree(fake_ndws.processed_dir, machine_a)
    row = _trained_run(tmp_path, data={"fake": False, "dir": str(machine_a)})
    run_dir = tmp_path / "runs" / row["run_name"]
    machine_b = machine_a.rename(tmp_path / "machine_b")
    with pytest.raises(FileNotFoundError):
        evaluate_run(run_dir, device=torch.device("cpu"))
    out = tmp_path / "test.csv"
    main([str(run_dir), "--device", "cpu", "--out", str(out),
          "--override", f"data.dir={machine_b.as_posix()}", "--override", "data.in_memory=true"])
    rows = _read_csv(out)
    assert rows[0]["run_name"] == row["run_name"] and rows[0]["split"] == "test"


def test_override_refuses_a_result_key(tmp_path) -> None:
    row = _trained_run(tmp_path)
    pattern = str(tmp_path / "runs" / row["run_name"])
    with pytest.raises(KeyError, match="model.depth"):
        main([pattern, "--device", "cpu", "--no-write", "--override", "model.depth=2"])


def test_expand_runs_needs_a_checkpoint(tmp_path) -> None:
    (tmp_path / "empty_run").mkdir()
    with pytest.raises(FileNotFoundError):
        expand_runs([str(tmp_path / "empty_*")])


def test_config_mode_requires_the_equivariance_test() -> None:
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIGS / "equi.yaml")])


# ---- equivariance test -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["equi", "equi_huygens", "persistence"])
def test_equivariant_models_pass(name) -> None:
    torch.manual_seed(0)
    model = build_model({"model": {"name": name, "base_channels": 2, "depth": 2, "K": 4,
                                   "extinction": True, "spot_ignition": False,
                                   "kappa": 1.0}})
    res = equivariance_test(model, _loader(), dtype=torch.float64)
    assert res["n_samples"] == 4
    assert res["max_gap"] < 1e-10
    assert set(res) == {c for c in EQ_COLUMNS if c.startswith(("max_gap", "mean_gap"))} | {
        "n_samples"}


def test_unet_is_not_equivariant() -> None:
    torch.manual_seed(0)
    model = build_model({"model": {"name": "unet", "base_channels": 4, "depth": 2}})
    res = equivariance_test(model, _loader(), dtype=torch.float64)
    assert res["max_gap"] > 1e-4
    assert res["mean_gap"] > 0
