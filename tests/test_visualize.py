"""Tests for the helpers of the wind sanity check (src/visualize.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from src.constants import N_CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.visualize import COLORS, fire_rgb, plot_wind_arrows  # noqa: E402


def _masks():
    prev = np.zeros((16, 16))
    prev[8, 8] = 1
    return prev, np.zeros((16, 16))


def test_fire_rgb_colors():
    prev, y = _masks()
    y[8, 8] = 1  # still burning: drawn as fire today
    y[9, 8] = 1  # new fire
    y[0, 0] = -1
    img = fire_rgb(prev, y)
    assert np.allclose(img[8, 8], to_rgb(COLORS["fire_today"]))
    assert np.allclose(img[9, 8], to_rgb(COLORS["fire_new"]))
    assert np.allclose(img[0, 0], to_rgb(COLORS["unknown"]))
    assert np.allclose(img[5, 5], to_rgb(COLORS["surface"]))


def test_arrows_follow_row0_north():
    """A northward wind (v > 0) is drawn upwards: towards row 0."""
    prev, y = _masks()
    x = np.zeros((N_CHANNELS, 16, 16), dtype=np.float32)
    x[PREV_FIRE_IDX] = prev
    x[VECTOR_IDX[1]] = 2.0
    fig, ax = plt.subplots()
    plot_wind_arrows(x, y, ax, step=4)
    q = ax.collections[0]
    assert np.all(q.V < 0) and np.all(q.U == 0)  # d_row = -v
    plt.close(fig)


def test_fire_rgb_and_plot_run():
    prev, y = _masks()
    prev[0, :] = -1
    y[9, 8] = 1
    img = fire_rgb(prev, y)
    assert img.shape == (16, 16, 3)
    assert not np.allclose(img[8, 8], img[9, 8])  # today vs new fire
    x = np.zeros((N_CHANNELS, 16, 16), dtype=np.float32)
    x[PREV_FIRE_IDX] = prev
    x[VECTOR_IDX[0]] = 2.0
    fig, ax = plt.subplots()
    plot_wind_arrows(x, y, ax, step=4)
    plt.close(fig)


# ---- R map, probability, data curves, fields figure ------------------------------------

import csv  # noqa: E402
import shutil  # noqa: E402

import pytest  # noqa: E402

from src.train import CSV_COLUMNS, ROOT, build_config, merge, run  # noqa: E402
from src.visualize import (  # noqa: E402
    REFERENCE,
    curve_stats,
    figure_data_curves,
    figure_fields,
    gain_stats,
    load_results,
    main,
    pick_samples,
    plot_probability,
    plot_R_map,
    series_key,
)


def test_R_map_arrows_follow_row0_north():
    """Learned w is (u, v) like the wind: a northward w is drawn towards row 0."""
    R = np.random.default_rng(0).random((16, 16))
    w = np.zeros((2, 16, 16))
    w[1] = 1.0
    elev = np.add.outer(np.arange(16.0), np.arange(16.0))
    fig, ax = plt.subplots()
    plot_R_map(R, w, elev, ax, step=4, prev=(R > 0.9).astype(float))
    q = [c for c in ax.collections if hasattr(c, "U")][0]
    assert np.all(q.V < 0) and np.all(q.U == 0)
    plt.close(fig)


def test_plot_probability_runs():
    prev, y = _masks()
    y[9, 8] = 1
    y[0, :3] = -1
    fig, ax = plt.subplots()
    im = plot_probability(np.full((16, 16), 0.2), prev, y, ax)
    assert im.get_clim() == (0.0, 1.0)
    plt.close(fig)


def _results_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in CSV_COLUMNS})


def _row(model, fraction, seed, auc, aug=False, loss="bce-w3.0", K=16):
    return {"model": model, "augment_d4": str(aug), "fraction": fraction, "seed": seed,
            "loss": loss, "split": "val", "K": K, "extinction": "True",
            "spot_ignition": "False", "auc_pr": auc, "auc_pr_ignition": auc / 2}


def test_curve_and_gain_stats(tmp_path):
    rows = [_row("unet", f, s, 0.2 + f / 10 + s / 100) for f in (0.1, 1.0) for s in (0, 1)]
    rows += [_row("equi", f, s, 0.25 + f / 10 + s / 100) for f in (0.1, 1.0) for s in (0, 1)]
    rows += [_row("unet", 0.1, 0, 0.9, loss="focal")]          # other loss: filtered out
    rows += [_row("unet", 1.0, 1, 0.5)]                         # re-run: the last row wins
    rows += [_row("persistence", 1.0, 0, 0.06)]
    rows += [_row("position", 1.0, 0, 0.16)]                    # baseline: not a series
    rows += [_row("unet_huygens", 0.1, 0, 0.3, K=8)]            # non-default option
    path = tmp_path / "m.csv"
    _results_csv(path, rows)
    kept = load_results(path, loss="bce-w3.0", split="val")
    stats = curve_stats(kept, "auc_pr")
    assert stats[REFERENCE][1.0][2] == pytest.approx(0.5)      # max: the re-run
    assert stats[REFERENCE][0.1][0] == pytest.approx(0.215)    # mean of 0.21 and 0.22
    assert ("unet_huygens", False, (("K", "8"),)) in stats
    assert not any(k[0] in ("persistence", "position") for k in stats)
    gains = gain_stats(kept, "auc_pr")
    assert gains[("equi", False, None)][0.1][0] == pytest.approx(0.05)
    assert REFERENCE not in gains
    assert series_key(_row("unet", 1.0, 0, 0.1, aug=True)) == ("unet", True, None)

    out = figure_data_curves(path, tmp_path / "curves.png")
    assert out.exists() and out.stat().st_size > 0


def test_pick_samples_skips_near_duplicates():
    x = np.zeros((3, 12, 16, 16))
    y = np.zeros((3, 16, 16))
    y[0, 2:10, 2:10] = 1
    y[1, 2:10, 2:9] = 1      # same fire as sample 0
    y[2, 12:15, 12:15] = 1   # another fire, smaller
    assert pick_samples(x, y, 2) == [0, 2]


def test_pick_samples_typical():
    # New fire pixels: 1, 4, 9, 16, 25 (median 9); sample 5 has no fire on day J, sample 6
    # no new fire: neither is a candidate.
    x = np.zeros((7, 12, 16, 16))
    y = np.zeros((7, 16, 16))
    for i, side in enumerate([1, 2, 3, 4, 5]):
        x[i, PREV_FIRE_IDX, 15, 15] = 1
        y[i, :side, :side] = 1
    y[5, :3, :3] = 1
    x[6, PREV_FIRE_IDX, 0, 0] = y[6, 0, 0] = 1
    assert pick_samples(x, y, 3, max_overlap=1.0, kind="typical") == [2, 1, 3]
    with pytest.raises(ValueError):
        pick_samples(x, y, 3, kind="median")


@pytest.mark.parametrize("name", ["unet", "unet_huygens"])
def test_figure_fields(tmp_path, name):
    cfg = build_config(ROOT / "configs" / "dummy.yaml", {
        "data": {"fake_n": 8},
        "train": {"epochs": 1, "batch_size": 4, "num_workers": 0, "device": "cpu"},
        "out": {"dir": str(tmp_path / "runs"), "metrics_csv": str(tmp_path / "m.csv")},
    })
    row = run(merge(cfg, {"name": name, "model": {"name": name, "base_channels": 2,
                                                  "depth": 2, "K": 2}}))
    out = figure_fields(tmp_path / "runs" / row["run_name"], tmp_path / "f.png", n=2)
    assert out.exists() and out.stat().st_size > 0


def test_figure_fields_with_spot_ignition(tmp_path):
    # A fourth column, s(x), for a Huygens model with spontaneous ignition.
    cfg = build_config(ROOT / "configs" / "dummy.yaml", {
        "data": {"fake_n": 8},
        "train": {"epochs": 1, "batch_size": 4, "num_workers": 0, "device": "cpu"},
        "out": {"dir": str(tmp_path / "runs"), "metrics_csv": str(tmp_path / "m.csv")},
    })
    row = run(merge(cfg, {"name": "unet_huygens",
                          "model": {"name": "unet_huygens", "base_channels": 2, "depth": 2,
                                    "K": 2, "spot_ignition": True}}))
    out = figure_fields(tmp_path / "runs" / row["run_name"], tmp_path / "f.png", n=2)
    assert out.exists() and out.stat().st_size > 0


def test_figure_fields_with_moved_data(tmp_path, fake_ndws):
    # A run trained on another machine: --override data.dir points to the local data.
    machine_a = tmp_path / "machine_a"
    shutil.copytree(fake_ndws.processed_dir, machine_a)
    cfg = build_config(ROOT / "configs" / "dummy.yaml", {
        "data": {"fake": False, "dir": str(machine_a)},
        "train": {"epochs": 1, "batch_size": 4, "num_workers": 0, "device": "cpu"},
        "out": {"dir": str(tmp_path / "runs"), "metrics_csv": str(tmp_path / "m.csv")},
    })
    row = run(cfg)
    machine_b = machine_a.rename(tmp_path / "machine_b")
    run_dir = tmp_path / "runs" / row["run_name"]
    with pytest.raises(FileNotFoundError):
        figure_fields(run_dir, tmp_path / "f.png", n=1)
    out = main(["fields", str(run_dir), "--out", str(tmp_path / "g.png"), "--n", "1",
                "--override", f"data.dir={machine_b.as_posix()}"])
    assert out.exists()
