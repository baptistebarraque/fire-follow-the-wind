"""Tests of the training script: configs, ablation grids, and end-to-end runs on tiny data."""

from __future__ import annotations

import copy
import csv

import pytest
import torch

from src.dataset import subset_size
from src.models import build_model
from src.train import (
    CSV_COLUMNS,
    ROOT,
    build_config,
    build_scheduler,
    comparable_config,
    dotted_to_nested,
    expand_ablation,
    find_finished_run,
    load_yaml,
    loss_tag,
    main,
    merge,
    num_epochs,
    parse_only,
    parse_overrides,
    run,
    select_runs,
    steps_per_epoch,
)

CONFIGS = ROOT / "configs"


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fast_cfg(tmp_path, **sections) -> dict:
    """Fake data, tiny model and budget, outputs in tmp_path."""
    cfg = build_config(CONFIGS / "dummy.yaml", {
        "data": {"fake_n": 16},
        "train": {"epochs": 2, "batch_size": 4},
        "out": {"dir": str(tmp_path / "runs"), "metrics_csv": str(tmp_path / "metrics.csv")},
    })
    return merge(cfg, sections)


# ---- configs ---------------------------------------------------------------------------


def test_merge_is_recursive_and_rejects_unknown_keys() -> None:
    base = {"a": 1, "s": {"x": 1, "y": 2}}
    assert merge(base, {"s": {"y": 3}}) == {"a": 1, "s": {"x": 1, "y": 3}}
    assert base == {"a": 1, "s": {"x": 1, "y": 2}}  # not modified
    with pytest.raises(KeyError, match="s.z"):
        merge(base, {"s": {"z": 0}})
    with pytest.raises(TypeError):
        merge(base, {"s": 5})


def test_parse_overrides() -> None:
    nested = parse_overrides(["train.lr=1e-4", "seed=2", "loss.name=focal",
                              "data.augment_d4=true", "model.base_channels=null"])
    assert nested == {
        "train": {"lr": 1e-4}, "seed": 2, "loss": {"name": "focal"},
        "data": {"augment_d4": True}, "model": {"base_channels": None},
    }
    with pytest.raises(ValueError):
        parse_overrides(["seed"])


ABLATION_FILES = ("ablation", "ablation_huygens", "ablation_k", "ablation_low_data",
                  "loss_comparison", "weight_decay")


@pytest.mark.parametrize("path", sorted(p for p in CONFIGS.glob("*.yaml")
                                        if p.stem not in ABLATION_FILES),
                         ids=lambda p: p.stem)
def test_every_config_builds(path) -> None:
    cfg = build_config(path)
    assert cfg["name"] == path.stem
    assert set(cfg) == set(load_yaml(CONFIGS / "base.yaml"))


def test_typo_in_override_fails() -> None:
    with pytest.raises(KeyError):
        build_config(CONFIGS / "unet.yaml", dotted_to_nested({"train.learning_rate": 1e-3}))
    with pytest.raises(ValueError):
        build_config(CONFIGS / "unet.yaml", {"loss": {"name": "dice"}})


def test_expand_ablation_files() -> None:
    runs = expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))
    assert len(runs) == 5 * 3 * 3
    runs = expand_ablation(load_yaml(CONFIGS / "loss_comparison.yaml"))
    assert len(runs) == 6 * 3
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    tags = {loss_tag(c["loss"]) for c in cfgs}
    assert tags == {"bce-w1.0", "bce-w3.0", "bce-w10.0", "focal-g2.0-a0.25-nvalid",
                    "focal-g2.0-a0.5-nvalid", "focal-g2.0-a0.75-nvalid"}
    assert {c["seed"] for c in cfgs} == {0, 1, 2}


def test_expand_ablation_runs_every_variant_before_the_next_grid_point() -> None:
    spec = {"configs": ["configs/unet.yaml", "configs/equi.yaml"],
            "variants": [{"loss.pos_weight": 1.0}, {"loss.pos_weight": 3.0}],
            "grid": {"seed": [0, 1], "data.fraction": [0.1, 1.0]}}
    runs = expand_ablation(spec)
    assert len(runs) == 2 * 2 * 2 * 2
    points = [(flat["seed"], flat["data.fraction"]) for _, flat in runs]
    assert points == [(s, f) for s in (0, 1) for f in (0.1, 1.0) for _ in range(4)]
    first = {(c.name, flat["loss.pos_weight"]) for c, flat in runs[:4]}
    assert first == {(n, w) for n in ("unet.yaml", "equi.yaml") for w in (1.0, 3.0)}


def test_expand_ablation_without_configs_or_grid() -> None:
    assert expand_ablation({}) == [(None, {})]
    assert len(expand_ablation({"grid": {"seed": [0, 1], "data.fraction": [0.1, 1.0]}})) == 4
    with pytest.raises(KeyError):
        expand_ablation({"grids": {}})


def test_unknown_scheduler_fails() -> None:
    with pytest.raises(ValueError, match="scheduler"):
        build_config(CONFIGS / "unet.yaml", {"train": {"scheduler": "step"}})


# ---- training budget and learning-rate schedule ----------------------------------------


def test_steps_per_epoch_drops_the_last_incomplete_batch() -> None:
    assert steps_per_epoch(1498, 64) == 23
    assert steps_per_epoch(128, 64) == 2
    assert steps_per_epoch(64, 64) == 1   # a single full batch: kept
    assert steps_per_epoch(10, 64) == 1   # a single incomplete batch: kept


def test_num_epochs_reaches_min_steps() -> None:
    t = {"epochs": 30, "min_steps": 1740, "batch_size": 64}
    assert num_epochs(t, 14979) == 30           # 234 steps per epoch: epochs is enough
    assert num_epochs(t, 1498) == 76            # 23 steps per epoch: ceil(1740 / 23)
    assert num_epochs({**t, "min_steps": None}, 1498) == 30
    assert num_epochs({**t, "min_steps": 0}, 1498) == 30


def test_ablation_k_file() -> None:
    """configs/ablation_k.yaml: unet_huygens at 100 %, K = 8, 16, 32 x 3 seeds, every K at
    seed 0 first. The K = 16 runs are those of the main ablation (same config up to the
    paths), so --skip-done does not train them twice."""
    runs = expand_ablation(load_yaml(CONFIGS / "ablation_k.yaml"))
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    assert [(c["seed"], c["model"]["K"]) for c in cfgs] == [
        (s, k) for s in (0, 1, 2) for k in (8, 16, 32)]
    assert {(c["name"], c["model"]["name"], c["data"]["fraction"]) for c in cfgs} == {
        ("unet_huygens", "unet_huygens", 1.0)}
    main_runs = [build_config(c, dotted_to_nested(flat))
                 for c, flat in expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))]
    main_keys = [comparable_config(c) for c in main_runs]
    shared = [c for c in cfgs if comparable_config(c) in main_keys]
    assert [(c["seed"], c["model"]["K"]) for c in shared] == [(0, 16), (1, 16), (2, 16)]


def test_ablation_huygens_file() -> None:
    """configs/ablation_huygens.yaml: unet_huygens at 10, 25 and 100 %, spot_ignition x
    augment_d4 (2 x 2) x 3 seeds, every variant of a (fraction, seed) before the next one.
    The runs without either option are those of the main ablation (same config up to the
    paths), so --skip-done does not train them twice: 27 new runs."""
    runs = expand_ablation(load_yaml(CONFIGS / "ablation_huygens.yaml"))
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    variants = ((False, False), (True, False), (False, True), (True, True))
    key = [(c["data"]["fraction"], c["seed"], c["model"]["spot_ignition"],
            c["data"]["augment_d4"]) for c in cfgs]
    assert key == [(f, s, spot, d4) for f in (0.1, 0.25, 1.0) for s in (0, 1, 2)
                   for spot, d4 in variants]
    assert {(c["name"], c["model"]["name"], c["model"]["K"]) for c in cfgs} == {
        ("unet_huygens", "unet_huygens", 16)}
    main_runs = [build_config(c, dotted_to_nested(flat))
                 for c, flat in expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))]
    main_keys = [comparable_config(c) for c in main_runs]
    shared = [k for c, k in zip(cfgs, key, strict=True) if comparable_config(c) in main_keys]
    assert shared == [(f, s, False, False) for f in (0.1, 0.25, 1.0) for s in (0, 1, 2)]


def test_ablation_low_data_file() -> None:
    """configs/ablation_low_data.yaml: unet, unet_d4 and equi at 5 % then 2 %, 3 seeds,
    every model of a (fraction, seed) before the next one; the settings of the main
    ablation apart from the fraction (no run in common: --skip-done trains all 18)."""
    runs = expand_ablation(load_yaml(CONFIGS / "ablation_low_data.yaml"))
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    key = [(c["data"]["fraction"], c["seed"], c["name"]) for c in cfgs]
    assert key == [(f, s, m) for f in (0.05, 0.02) for s in (0, 1, 2)
                   for m in ("unet", "unet_d4", "equi")]
    main_runs = [build_config(c, dotted_to_nested(flat))
                 for c, flat in expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))]
    main = {(c["name"], c["seed"]): c for c in main_runs if c["data"]["fraction"] == 0.1}
    for c in cfgs:
        ref = copy.deepcopy(main[(c["name"], c["seed"])])
        ref["data"]["fraction"] = c["data"]["fraction"]
        assert comparable_config(c) == comparable_config(ref)
    assert [num_epochs(c["train"], subset_size(14979, c["data"]["fraction"]))
            for c in cfgs[::9]] == [159, 435]


def test_weight_decay_file() -> None:
    """configs/weight_decay.yaml: unet and unet_huygens at 100 %, seed 0, weight decay 1e-4,
    1e-2, 1e-1 (floats, not strings). The 1e-4 runs are those of the main ablation (unet)
    and of ablation_k (unet_huygens, K = 16): --skip-done reuses them."""
    runs = expand_ablation(load_yaml(CONFIGS / "weight_decay.yaml"))
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    assert [(c["name"], c["train"]["weight_decay"]) for c in cfgs] == [
        (name, wd) for name in ("unet", "unet_huygens") for wd in (1e-4, 1e-2, 1e-1)]
    assert all(isinstance(c["train"]["weight_decay"], float) for c in cfgs)
    assert {(c["seed"], c["data"]["fraction"], c["model"]["K"]) for c in cfgs} == {(0, 1.0, 16)}
    done = [comparable_config(build_config(c, dotted_to_nested(flat)))
            for name in ("ablation.yaml", "ablation_k.yaml")
            for c, flat in expand_ablation(load_yaml(CONFIGS / name))]
    shared = [(c["name"], c["train"]["weight_decay"]) for c in cfgs
              if comparable_config(c) in done]
    assert shared == [("unet", 1e-4), ("unet_huygens", 1e-4)]


def test_min_steps_of_the_ablation() -> None:
    """With the defaults of base.yaml on NDWS (14,979 training samples): 30 epochs at 25 %
    and 100 % (the loss comparison at 25 % is unchanged), 76 at 10 %."""
    runs = expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))
    epochs = {}
    for c, flat in runs:
        cfg = build_config(c, dotted_to_nested(flat))
        f = cfg["data"]["fraction"]
        epochs.setdefault(f, set()).add(num_epochs(cfg["train"], subset_size(14979, f)))
    assert epochs == {0.1: {76}, 0.25: {30}, 1.0: {30}}


def test_cosine_scheduler_decays_to_zero() -> None:
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-3)
    sched = build_scheduler(opt, "cosine", total_steps=10)
    lrs = []
    for _ in range(12):  # past the end: stays at 0
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[5] == pytest.approx(0.5e-3)
    assert lrs[10] == pytest.approx(0.0, abs=1e-12) and lrs[11] == pytest.approx(0.0, abs=1e-12)
    assert all(a >= b for a, b in zip(lrs[:-1], lrs[1:], strict=True))
    assert build_scheduler(opt, "none", total_steps=10) is None


def test_run_follows_min_steps_and_the_schedule(tmp_path) -> None:
    # 16 fake samples, batch 4: 4 steps per epoch, so min_steps 8 needs 2 epochs.
    row = run(_fast_cfg(tmp_path, train={"epochs": 1, "min_steps": 8}))
    run_dir = tmp_path / "runs" / row["run_name"]
    history = _read_csv(run_dir / "history.csv")
    assert [int(h["epoch"]) for h in history] == [1, 2]
    # Cosine over 8 steps: lr 1e-3 at step 0, 0.5e-3 at step 4 (start of epoch 2).
    assert [float(h["lr"]) for h in history] == pytest.approx([1e-3, 0.5e-3])
    assert torch.load(run_dir / "best.pt", weights_only=False)["epochs"] == 2
    # Constant learning rate without a schedule.
    row = run(_fast_cfg(tmp_path, train={"scheduler": "none"}))
    history = _read_csv(tmp_path / "runs" / row["run_name"] / "history.csv")
    assert [float(h["lr"]) for h in history] == pytest.approx([1e-3, 1e-3])


def test_dry_run_ignores_min_steps(tmp_path) -> None:
    row = run(_fast_cfg(tmp_path, train={"min_steps": 1000}), dry_run=True)
    assert len(_read_csv(tmp_path / "runs" / row["run_name"] / "history.csv")) == 1


# ---- models ----------------------------------------------------------------------------


def test_persistence_and_dummy_models() -> None:
    x = torch.randn(2, 12, 64, 64)
    x[:, 11] = (torch.rand(2, 64, 64) < 0.1).float()
    pers = build_model({"model": {"name": "persistence"}})
    assert sum(p.numel() for p in pers.parameters()) == 0
    out = pers(x)
    assert out.shape == (2, 1, 64, 64)
    assert torch.equal(out[:, 0] > 0, x[:, 11] > 0.5)
    assert build_model({"model": {"name": "dummy"}})(x).shape == (2, 1, 64, 64)


def test_position_prior_fit() -> None:
    model = build_model({"model": {"name": "position"}})
    assert sum(p.numel() for p in model.parameters()) == 0
    y = torch.zeros(4, 64, 64)
    y[:, 30:34, 30:34] = 1          # always on fire at the centre
    y[:2, 0, 0] = 1                 # half of the samples at a corner
    valid = torch.ones(4, 64, 64, dtype=torch.bool)
    valid[0, 0, 0] = False          # 1 fire out of 3 valid samples at that corner
    model.fit([{"y": y[:2], "valid": valid[:2]}, {"y": y[2:], "valid": valid[2:]}])
    prob = torch.sigmoid(model(torch.zeros(3, 12, 64, 64)))
    assert prob.shape == (3, 1, 64, 64)
    assert torch.allclose(prob[:, 0, 31, 31], torch.tensor(1.0), atol=1e-5)
    assert prob[0, 0, 0, 0].item() == pytest.approx(1 / 3, abs=1e-5)
    assert prob[0, 0, 10, 10].item() < 1e-5   # never on fire
    # Same map for every sample, whatever the inputs; held in the state dict.
    assert torch.equal(prob[0], prob[2])
    loaded = build_model({"model": {"name": "position"}})
    loaded.load_state_dict(model.state_dict())
    assert torch.equal(loaded(torch.randn(1, 12, 64, 64)), model(torch.zeros(1, 12, 64, 64)))


# ---- end-to-end runs -------------------------------------------------------------------


def test_dry_run_writes_no_metrics_row(tmp_path) -> None:
    row = run(_fast_cfg(tmp_path), dry_run=True)
    assert set(row) == set(CSV_COLUMNS)
    run_dir = tmp_path / "runs" / row["run_name"]
    assert row["run_name"].startswith("dryrun_")
    assert (run_dir / "best.pt").exists() and (run_dir / "config.yaml").exists()
    assert len(_read_csv(run_dir / "history.csv")) == 1
    assert not (tmp_path / "metrics.csv").exists()


def test_runs_append_to_metrics_csv(tmp_path) -> None:
    cfg = _fast_cfg(tmp_path, train={"grad_clip": 1.0})
    row1 = run(cfg)
    row2 = run(merge(cfg, {"loss": {"name": "focal"}}))
    assert row1["run_name"] != row2["run_name"]

    rows = _read_csv(tmp_path / "metrics.csv")
    assert list(rows[0]) == CSV_COLUMNS
    assert [r["loss"] for r in rows] == ["bce-w3.0", "focal-g2.0-a0.25-nvalid"]
    assert all(r["split"] == "val" and 1 <= int(r["best_epoch"]) <= 2 for r in rows)
    assert all(0.0 <= float(r["auc_pr"]) <= 1.0 for r in rows)

    history = _read_csv(tmp_path / "runs" / row1["run_name"] / "history.csv")
    assert [int(h["epoch"]) for h in history] == [1, 2]
    best = max(history, key=lambda h: float(h["val_auc_pr"]))
    assert int(best["epoch"]) == row1["best_epoch"]

    ckpt = torch.load(tmp_path / "runs" / row1["run_name"] / "best.pt", weights_only=False)
    assert ckpt["epoch"] == row1["best_epoch"]
    assert ckpt["val"]["threshold"] == pytest.approx(row1["threshold"], abs=1e-6)
    build_model(ckpt["config"]).load_state_dict(ckpt["model"])


def test_metrics_csv_with_other_columns_is_refused(tmp_path) -> None:
    (tmp_path / "metrics.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        run(_fast_cfg(tmp_path, train={"epochs": 1}))


def test_persistence_is_evaluated_without_training(tmp_path) -> None:
    row = run(_fast_cfg(tmp_path, name="persistence", model={"name": "persistence"}))
    assert row["n_params"] == 0 and row["best_epoch"] == 0
    assert row["auc_pr"] > 0
    # FakeDataset: tomorrow = today grown downwind, so every changing pixel ignites, and
    # persistence never predicts an ignition.
    assert row["f1_changed"] == 0.0


def test_position_prior_is_fitted_then_evaluated(tmp_path) -> None:
    row = run(_fast_cfg(tmp_path, name="position", model={"name": "position"}))
    assert row["n_params"] == 0 and row["best_epoch"] == 0
    assert 0.0 < row["auc_pr"] <= 1.0
    ckpt = torch.load(tmp_path / "runs" / row["run_name"] / "best.pt", weights_only=False)
    assert ckpt["model"]["logit_map"].abs().sum() > 0   # fitted, not the initial zeros
    build_model(ckpt["config"]).load_state_dict(ckpt["model"])


def test_run_on_processed_data(tmp_path, fake_ndws) -> None:
    cfg = _fast_cfg(
        tmp_path,
        data={"fake": False, "dir": str(fake_ndws.processed_dir), "augment_d4": True},
        model={"name": "unet", "base_channels": 4},
        train={"epochs": 1},
    )
    row = run(cfg)
    assert row["n_params"] > 0
    assert len(_read_csv(tmp_path / "metrics.csv")) == 1


def test_main_ablation_with_overrides(tmp_path) -> None:
    ablation = tmp_path / "abl.yaml"
    ablation.write_text(
        f"configs: [{(CONFIGS / 'dummy.yaml').as_posix()}]\n"
        "variants:\n  - {loss.name: bce}\n  - {loss.name: focal}\n"
        "grid:\n  seed: [0, 1]\n",
        encoding="utf-8",
    )
    rows = main(["--ablation", str(ablation), "--dry-run",
                 "--override", f"out.dir={(tmp_path / 'runs').as_posix()}",
                 "--override", "data.fake_n=8"])
    assert len(rows) == 4
    assert [r["seed"] for r in rows] == [0, 0, 1, 1]
    assert [r["loss"].split("-")[0] for r in rows] == ["bce", "focal", "bce", "focal"]


@pytest.mark.parametrize("name", ["unet_huygens", "equi_huygens"])
def test_huygens_models_train(tmp_path, name) -> None:
    cfg = _fast_cfg(tmp_path, name=name, model={"name": name, "base_channels": 2, "K": 4},
                    train={"epochs": 1})
    row = run(cfg)
    assert row["model"] == name and row["K"] == 4
    assert row["extinction"] is True and row["spot_ignition"] is False
    assert row["n_params"] > 0 and 0.0 <= row["auc_pr"] <= 1.0


# ---- --skip-done -------------------------------------------------------------------------


def _skip_ablation(tmp_path, *extra: str) -> list[dict]:
    """A 2-run sweep (dummy model, fake data, seeds 0 and 1) with outputs in tmp_path."""
    ablation = tmp_path / "abl.yaml"
    ablation.write_text(f"configs: [{(CONFIGS / 'dummy.yaml').as_posix()}]\n"
                        "grid:\n  seed: [0, 1]\n", encoding="utf-8")
    return main(["--ablation", str(ablation),
                 "--override", f"out.dir={(tmp_path / 'runs').as_posix()}",
                 "--override", f"out.metrics_csv={(tmp_path / 'metrics.csv').as_posix()}",
                 "--override", "data.fake_n=8", *extra])


def test_skip_done_skips_finished_runs(tmp_path) -> None:
    first = _skip_ablation(tmp_path)
    again = _skip_ablation(tmp_path, "--skip-done",
                           "--override", "train.device=cpu")  # result-independent key
    assert [r["run_name"] for r in again] == [r["run_name"] for r in first]
    assert len(_read_csv(tmp_path / "metrics.csv")) == 2  # nothing re-run
    assert len(list((tmp_path / "runs").iterdir())) == 2


def test_skip_done_reruns_when_the_config_differs(tmp_path) -> None:
    _skip_ablation(tmp_path)
    again = _skip_ablation(tmp_path, "--skip-done", "--override", "train.lr=0.01")
    assert len(_read_csv(tmp_path / "metrics.csv")) == 4
    assert all(isinstance(r["best_epoch"], int) for r in again)  # fresh rows from run()


def test_skip_done_reruns_an_interrupted_run(tmp_path) -> None:
    first = _skip_ablation(tmp_path)
    # Simulate an interruption of the seed-1 run: its CSV line was never written.
    csv_path = tmp_path / "metrics.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines(keepends=True)
    csv_path.write_text("".join(lines[:2]), encoding="utf-8")
    again = _skip_ablation(tmp_path, "--skip-done")
    assert again[0]["run_name"] == first[0]["run_name"]  # seed 0: skipped
    assert again[1]["run_name"] != first[1]["run_name"]  # seed 1: run again
    assert [r["seed"] for r in _read_csv(csv_path)] == ["0", "1"]


def test_find_finished_run_needs_the_run_folder(tmp_path) -> None:
    cfg = _fast_cfg(tmp_path, train={"epochs": 1})
    assert find_finished_run(cfg) is None  # no CSV yet
    row = run(cfg)
    assert find_finished_run(cfg)["run_name"] == row["run_name"]
    other_machine = merge(cfg, {"data": {"dir": "/elsewhere", "in_memory": True},
                                "train": {"num_workers": 4}})
    assert find_finished_run(other_machine)["run_name"] == row["run_name"]
    assert find_finished_run(merge(cfg, {"seed": 1})) is None
    (tmp_path / "runs" / row["run_name"] / "config.yaml").unlink()
    assert find_finished_run(cfg) is None


def test_skip_done_with_dry_run_is_refused(tmp_path) -> None:
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIGS / "dummy.yaml"), "--dry-run", "--skip-done"])


# ---- --only and --max-hours --------------------------------------------------------------


def test_ablation_runs_fraction_by_fraction() -> None:
    runs = expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))
    fractions = [flat["data.fraction"] for _, flat in runs]
    assert fractions == [f for f in (0.1, 0.25, 1.0) for _ in range(15)]
    # Within a fraction: every model at seed 0, then seed 1, then seed 2.
    assert [flat["seed"] for _, flat in runs[:15]] == [s for s in (0, 1, 2) for _ in range(5)]


def test_select_runs_with_only() -> None:
    runs = expand_ablation(load_yaml(CONFIGS / "ablation.yaml"))
    cfgs = [build_config(c, dotted_to_nested(flat)) for c, flat in runs]
    kept = select_runs(cfgs, parse_only(["data.fraction=0.1,0.25"]))
    assert len(kept) == 30 and {c["data"]["fraction"] for c in kept} == {0.1, 0.25}
    kept = select_runs(cfgs, parse_only(["model.name=equi,equi_huygens", "seed=0"]))
    assert len(kept) == 6 and {c["seed"] for c in kept} == {0}
    assert {c["model"]["name"] for c in kept} == {"equi", "equi_huygens"}
    kept = select_runs(cfgs, parse_only(["data.augment_d4=true"]))
    assert {c["name"] for c in kept} == {"unet_d4"}
    assert select_runs(cfgs, parse_only(["data.fraction=1"])) == cfgs[30:]  # 1 == 1.0
    with pytest.raises(KeyError, match="data.fractoin"):
        select_runs(cfgs, parse_only(["data.fractoin=0.1"]))
    with pytest.raises(ValueError):
        parse_only(["seed"])


def test_main_only_runs_a_part(tmp_path) -> None:
    rows = _skip_ablation(tmp_path, "--only", "seed=1")
    assert [r["seed"] for r in rows] == [1]
    with pytest.raises(SystemExit):
        _skip_ablation(tmp_path, "--only", "seed=7")


def test_max_hours_stops_before_the_next_run(tmp_path, monkeypatch) -> None:
    import src.train as train

    clock = iter([0.0, 0.0, 2 * 3600.0])  # start, before run 1, before run 2
    monkeypatch.setattr(train, "_clock", lambda: next(clock))
    rows = _skip_ablation(tmp_path, "--max-hours", "1")
    assert [r["seed"] for r in rows] == [0]
    assert len(_read_csv(tmp_path / "metrics.csv")) == 1
    # The same command with --skip-done resumes: seed 0 skipped, seed 1 run.
    monkeypatch.setattr(train, "_clock", lambda: 0.0)
    rows = _skip_ablation(tmp_path, "--max-hours", "1", "--skip-done")
    assert len(_read_csv(tmp_path / "metrics.csv")) == 2
    assert isinstance(rows[1]["best_epoch"], int) and not isinstance(rows[0]["best_epoch"], int)
