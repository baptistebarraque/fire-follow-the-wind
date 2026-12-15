"""Tests for src/prepare_data.py on a tiny fake NDWS dataset (fixture ``fake_ndws``)."""

import json

import numpy as np
import pytest

from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX, H, W
from src.prepare_data import (
    NORM_STATS_FILE,
    compute_norm_stats,
    find_tfrecords,
    main,
    record_to_arrays,
)
from src.wind import clean_patch_wind
from tests.conftest import EVAL_OFFSET, N_BAD_WIND


def _load(d, split):
    return np.load(d / f"{split}_x.npy"), np.load(d / f"{split}_y.npy")


def test_find_tfrecords(fake_ndws):
    files = find_tfrecords(fake_ndws.raw_dir.parent)
    assert set(files) == {"train", "val", "test"}
    assert [f.name for f in files["train"]] == [
        "next_day_wildfire_spread_train_00.tfrecord",
        "next_day_wildfire_spread_train_01.tfrecord",
    ]


def test_shapes_dtypes_and_counts(fake_ndws):
    for split, recs in fake_ndws.records.items():
        x, y = _load(fake_ndws.processed_dir, split)
        assert x.shape == (len(recs), len(CHANNELS), H, W) and x.dtype == np.float32
        assert y.shape == (len(recs), H, W) and y.dtype == np.int8
        assert fake_ndws.stats["n_samples"][split] == len(recs)
    assert not list(fake_ndws.processed_dir.glob("*.partial.npy"))


def test_channels_in_order_and_raw_values(fake_ndws):
    x, y = _load(fake_ndws.processed_dir, "train")
    for i, rec in enumerate(fake_ndws.records["train"]):
        for c, name in enumerate(CHANNELS):
            if c in VECTOR_IDX:
                continue
            np.testing.assert_array_equal(x[i, c], rec[name].reshape(H, W))
        np.testing.assert_array_equal(y[i], rec["FireMask"].reshape(H, W))


def test_wind_converted_before_normalization(fake_ndws):
    """x holds the raw (u, v) in m/s: the norm equals the raw speed on valid pixels."""
    x, _ = _load(fake_ndws.processed_dir, "train")
    iu, iv = VECTOR_IDX
    for i, rec in enumerate(fake_ndws.records["train"]):
        u, v, _ = clean_patch_wind(rec["th"].reshape(H, W), rec["vs"].reshape(H, W))
        np.testing.assert_array_equal(x[i, iu], u)
        np.testing.assert_array_equal(x[i, iv], v)
    speed = np.hypot(x[1:, iu], x[1:, iv])
    raw = np.stack([r["vs"] for r in fake_ndws.records["train"][1:]]).reshape(speed.shape)
    np.testing.assert_allclose(speed, raw, rtol=1e-5)


def test_minus_one_kept(fake_ndws):
    x, y = _load(fake_ndws.processed_dir, "train")
    assert (x[:, PREV_FIRE_IDX] == -1).any()
    assert (y == -1).any()
    assert set(np.unique(x[:, PREV_FIRE_IDX])) <= {-1.0, 0.0, 1.0}
    assert set(np.unique(y)) <= {-1, 0, 1}


def test_wind_repair_counted(fake_ndws):
    assert fake_ndws.stats["wind_repaired_pixels"] == {"train": N_BAD_WIND, "val": 0, "test": 0}
    x, _ = _load(fake_ndws.processed_dir, "train")
    assert np.isfinite(x).all()


def test_norm_stats_file_matches_train_only(fake_ndws):
    with open(fake_ndws.processed_dir / NORM_STATS_FILE, encoding="utf-8") as f:
        stats = json.load(f)
    assert stats["channels"] == CHANNELS
    x, _ = _load(fake_ndws.processed_dir, "train")
    expected = compute_norm_stats(x)
    for name, s in expected["scalar"].items():
        for k, value in s.items():
            assert stats["scalar"][name][k] == pytest.approx(value)
    assert stats["wind_scale"] == pytest.approx(expected["wind_scale"])
    # The val split has +1000 on every scalar channel: it would show in the means.
    assert stats["scalar"]["tmmn"]["mean"] < 300 < 280 + EVAL_OFFSET


def test_norm_stats_structure(fake_ndws):
    stats = fake_ndws.stats
    iu, iv = VECTOR_IDX
    excluded = {CHANNELS[iu], CHANNELS[iv], CHANNELS[PREV_FIRE_IDX]}
    assert set(stats["scalar"]) == set(CHANNELS) - excluded
    # One single scale shared by u and v, no per-component statistics.
    assert "u" not in stats["scalar"] and "v" not in stats["scalar"]
    assert stats["wind_scale"] > 0 and stats["wind_max"] > 0
    for s in stats["scalar"].values():
        assert s["clip_min"] <= s["mean"] <= s["clip_max"] and s["std"] > 0


def test_compute_norm_stats_values():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, len(CHANNELS), 8, 8)).astype(np.float32)
    x[:, 0] = 5.0  # constant channel
    iu, iv = VECTOR_IDX
    x[:, iu], x[:, iv] = 3.0, 4.0  # speed 5 everywhere
    stats = compute_norm_stats(x)
    assert stats["scalar"]["elevation"] == pytest.approx(
        {"clip_min": 5.0, "clip_max": 5.0, "mean": 5.0, "std": 1.0}
    )
    assert stats["wind_scale"] == pytest.approx(5.0)
    assert stats["wind_max"] == pytest.approx(5.0)
    lo, hi = np.percentile(x[:, 3], [0.1, 99.9])
    clipped = np.clip(x[:, 3], lo, hi).astype(np.float64)
    assert stats["scalar"]["tmmn"]["mean"] == pytest.approx(clipped.mean())
    assert stats["scalar"]["tmmn"]["std"] == pytest.approx(clipped.std())


def test_record_to_arrays_rejects_bad_records(fake_ndws):
    rec = dict(fake_ndws.records["train"][1])
    rec["FireMask"] = rec["FireMask"].copy()
    rec["FireMask"][0] = 0.5
    with pytest.raises(ValueError, match="FireMask"):
        record_to_arrays(rec)
    rec = dict(fake_ndws.records["train"][1])
    rec["elevation"] = rec["elevation"][:100]
    with pytest.raises(ValueError, match="elevation"):
        record_to_arrays(rec)


def test_main_max_per_split(fake_ndws, tmp_path):
    main(["--raw", str(fake_ndws.raw_dir), "--out", str(tmp_path), "--max-per-split", "3"])
    x, y = _load(tmp_path, "train")
    assert x.shape[0] == y.shape[0] == 3
    ref, _ = _load(fake_ndws.processed_dir, "train")
    np.testing.assert_array_equal(x, ref[:3])
