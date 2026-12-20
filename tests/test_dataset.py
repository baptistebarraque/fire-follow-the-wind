"""Tests for src/dataset.py: sample contract (INIT_REPO §2.2), normalization, -1 handling,
deterministic subsampling and D4 augmentation (which must rotate the wind too)."""

import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src import d4
from src.constants import CHANNELS, PREV_FIRE_IDX, VECTOR_IDX, H, W
from src.dataset import (
    FakeDataset,
    NDWSDataset,
    load_norm_stats,
    normalize_x,
    subsample_indices,
)

KEYS = {"x", "y", "valid", "prev_valid"}


def check_contract(sample: dict) -> None:
    assert set(sample) == KEYS
    assert sample["x"].shape == (len(CHANNELS), H, W) and sample["x"].dtype == torch.float32
    assert sample["y"].shape == (H, W) and sample["y"].dtype == torch.float32
    assert sample["valid"].shape == (H, W) and sample["valid"].dtype == torch.bool
    assert sample["prev_valid"].shape == (H, W) and sample["prev_valid"].dtype == torch.bool
    assert set(sample["y"].unique().tolist()) <= {0.0, 1.0}
    assert set(sample["x"][PREV_FIRE_IDX].unique().tolist()) <= {0.0, 1.0}
    assert torch.isfinite(sample["x"]).all()


def raw_arrays(fake_ndws, split):
    d = fake_ndws.processed_dir
    return np.load(d / f"{split}_x.npy"), np.load(d / f"{split}_y.npy")


# --------------------------------------------------------------------------------------
# FakeDataset
# --------------------------------------------------------------------------------------


def test_fake_dataset_contract_and_determinism():
    ds = FakeDataset(n=16, seed=3)
    assert len(ds) == 16
    for i in range(len(ds)):
        s = ds[i]
        check_contract(s)
        again = ds[i]
        for k in KEYS:
            assert torch.equal(s[k], again[k])
        # The target contains the initial fire wherever both are known.
        prev = s["x"][PREV_FIRE_IDX]
        known = s["valid"] & s["prev_valid"]
        assert (s["y"][known] >= prev[known]).all()
        assert (prev[~s["prev_valid"]] == 0).all()
    other = FakeDataset(n=16, seed=4)[0]
    assert not torch.equal(other["x"], ds[0]["x"])


def test_fake_dataset_has_unknown_pixels_and_uniform_wind():
    ds = FakeDataset(n=32)
    samples = [ds[i] for i in range(len(ds))]
    assert any((~s["valid"]).any() for s in samples)
    assert any((~s["prev_valid"]).any() for s in samples)
    iu, iv = VECTOR_IDX
    for s in samples:
        assert s["x"][iu].unique().numel() == 1 and s["x"][iv].unique().numel() == 1
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_fake_dataset_dataloader():
    batch = next(iter(DataLoader(FakeDataset(n=8, augment_d4=True), batch_size=4)))
    assert batch["x"].shape == (4, len(CHANNELS), H, W)
    assert batch["valid"].dtype == torch.bool


# --------------------------------------------------------------------------------------
# NDWSDataset: contract and -1 handling
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_ndws_contract(fake_ndws, split):
    ds = NDWSDataset(fake_ndws.processed_dir, split)
    assert len(ds) == len(fake_ndws.records[split])
    for i in range(len(ds)):
        check_contract(ds[i])


def test_target_and_valid_follow_firemask(fake_ndws):
    ds = NDWSDataset(fake_ndws.processed_dir, "train")
    _, y_raw = raw_arrays(fake_ndws, "train")
    assert (y_raw == -1).any()
    for i in range(len(ds)):
        s = ds[i]
        assert torch.equal(s["valid"], torch.from_numpy(y_raw[i] != -1))
        assert torch.equal(s["y"], torch.from_numpy((y_raw[i] == 1).astype(np.float32)))


def test_prev_fire_minus_one_set_to_zero(fake_ndws):
    ds = NDWSDataset(fake_ndws.processed_dir, "train")
    x_raw, _ = raw_arrays(fake_ndws, "train")
    prev_raw = x_raw[:, PREV_FIRE_IDX]
    assert (prev_raw == -1).any()
    for i in range(len(ds)):
        s = ds[i]
        expected = torch.from_numpy((prev_raw[i] == 1).astype(np.float32))
        assert torch.equal(s["x"][PREV_FIRE_IDX], expected)
        assert torch.equal(s["prev_valid"], torch.from_numpy(prev_raw[i] != -1))


# --------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------


def test_train_scalars_standardized(fake_ndws):
    ds = NDWSDataset(fake_ndws.processed_dir, "train")
    x = torch.stack([ds[i]["x"] for i in range(len(ds))]).double()
    for name in fake_ndws.stats["scalar"]:
        ch = x[:, CHANNELS.index(name)]
        assert abs(ch.mean().item()) < 1e-3, name
        assert abs(ch.std(unbiased=False).item() - 1.0) < 1e-3, name


def test_val_uses_train_stats(fake_ndws):
    """The val split has +1000 on scalar channels: with train stats it is clipped at the
    train bound, hence constant after normalization."""
    ds = NDWSDataset(fake_ndws.processed_dir, "val")
    s = fake_ndws.stats["scalar"]["tmmn"]
    expected = (s["clip_max"] - s["mean"]) / s["std"]
    tmmn = ds[0]["x"][CHANNELS.index("tmmn")]
    torch.testing.assert_close(tmmn, torch.full_like(tmmn, expected))


def test_wind_direction_kept_and_common_scale(fake_ndws):
    ds = NDWSDataset(fake_ndws.processed_dir, "train")
    x_raw, _ = raw_arrays(fake_ndws, "train")
    iu, iv = VECTOR_IDX
    stats = fake_ndws.stats
    for i in range(len(ds)):
        u, v = ds[i]["x"][iu].double().numpy(), ds[i]["x"][iv].double().numpy()
        ru, rv = x_raw[i, iu].astype(np.float64), x_raw[i, iv].astype(np.float64)
        speed = np.hypot(ru, rv)
        # Same direction (cross product 0, dot product >= 0) ...
        np.testing.assert_allclose(u * rv - v * ru, 0.0, atol=1e-5)
        assert (u * ru + v * rv >= -1e-9).all()
        # ... and norm clipped at wind_max, divided by the shared wind_scale.
        expected = np.minimum(speed, stats["wind_max"]) / stats["wind_scale"]
        np.testing.assert_allclose(np.hypot(u, v), expected, rtol=1e-5, atol=1e-6)


def test_normalize_commutes_with_d4():
    """Normalizing then transforming equals transforming then normalizing: the wind
    clipping on the norm and the shared scale keep the D4 action intact."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(len(CHANNELS), H, W)).astype(np.float32) * 5
    x[PREV_FIRE_IDX] = rng.choice([-1.0, 0.0, 1.0], size=(H, W))
    iu, iv = VECTOR_IDX
    stats = {
        "channels": CHANNELS,
        "scalar": {c: {"clip_min": -3.0, "clip_max": 4.0, "mean": 0.5, "std": 2.0}
                   for i, c in enumerate(CHANNELS) if i not in (iu, iv, PREV_FIRE_IDX)},
        "wind_max": 6.0,
        "wind_scale": 3.0,
    }
    for g in range(d4.ORDER):
        a = d4.apply_d4(torch.from_numpy(normalize_x(x, stats)), g)
        b = torch.from_numpy(normalize_x(d4.apply_d4(torch.from_numpy(x), g).numpy(), stats))
        torch.testing.assert_close(a, b)


def test_load_norm_stats_checks_channels(fake_ndws):
    stats = dict(fake_ndws.stats)
    stats["channels"] = list(reversed(CHANNELS))
    with pytest.raises(ValueError, match="channels"):
        load_norm_stats(stats)
    stats = dict(fake_ndws.stats)
    stats["scalar"] = {k: v for k, v in stats["scalar"].items() if k != "NDVI"}
    with pytest.raises(ValueError, match="scalar"):
        load_norm_stats(stats)


# --------------------------------------------------------------------------------------
# Subsampling
# --------------------------------------------------------------------------------------


def test_subsample_indices_fraction_reproducible_nested():
    a = subsample_indices(1000, 0.1, seed=0)
    assert len(a) == 100 and len(np.unique(a)) == 100
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 1000
    np.testing.assert_array_equal(a, subsample_indices(1000, 0.1, seed=0))
    assert not np.array_equal(a, subsample_indices(1000, 0.1, seed=1))
    b = subsample_indices(1000, 0.25, seed=0)
    assert len(b) == 250 and set(a) <= set(b)
    np.testing.assert_array_equal(subsample_indices(1000, 1.0, seed=5), np.arange(1000))
    assert len(subsample_indices(5, 0.01, seed=0)) == 1


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_subsample_indices_invalid(fraction):
    with pytest.raises(ValueError):
        subsample_indices(10, fraction, seed=0)


def test_ndws_fraction_selects_samples(fake_ndws):
    full = NDWSDataset(fake_ndws.processed_dir, "train")
    part = NDWSDataset(fake_ndws.processed_dir, "train", fraction=0.25, seed=2)
    n = len(fake_ndws.records["train"])
    assert len(part) == round(0.25 * n)
    np.testing.assert_array_equal(part.indices, subsample_indices(n, 0.25, seed=2))
    for i, j in enumerate(part.indices):
        assert torch.equal(part[i]["x"], full[int(j)]["x"])


def test_in_memory_matches_memory_map(fake_ndws):
    a = NDWSDataset(fake_ndws.processed_dir, "train", fraction=0.5, seed=1)
    b = NDWSDataset(fake_ndws.processed_dir, "train", fraction=0.5, seed=1, in_memory=True)
    assert len(a) == len(b)
    for i in range(len(a)):
        for k in KEYS:
            assert torch.equal(a[i][k], b[i][k])


def test_lazy_open_and_pickle(fake_ndws):
    ds = NDWSDataset(fake_ndws.processed_dir, "train")
    first = ds[0]  # opens the memory maps
    blob = pickle.dumps(ds)
    assert len(blob) < 100_000  # paths and stats only, not the arrays
    clone = pickle.loads(blob)
    assert clone._x is None
    assert torch.equal(clone[0]["x"], first["x"])


# --------------------------------------------------------------------------------------
# D4 augmentation
# --------------------------------------------------------------------------------------


def _matching_element(aug: dict, ref: dict) -> int:
    """The D4 element g such that ``aug == g . ref`` on x (unique for random data)."""
    matches = [g for g in range(d4.ORDER) if torch.equal(aug["x"], d4.apply_d4(ref["x"], g))]
    assert len(matches) == 1, matches
    return matches[0]


@pytest.mark.parametrize("kind", ["ndws", "fake"])
def test_augmentation_is_d4_action_with_wind_rotation(fake_ndws, kind):
    if kind == "ndws":
        plain = NDWSDataset(fake_ndws.processed_dir, "train")
        aug = NDWSDataset(fake_ndws.processed_dir, "train", augment_d4=True)
    else:
        plain, aug = FakeDataset(n=8), FakeDataset(n=8, augment_d4=True)
    torch.manual_seed(0)
    seen = set()
    for _ in range(3):
        for i in range(len(plain)):
            a, ref = aug[i], plain[i]
            check_contract(a)  # PrevFireMask stays in {0, 1}
            g = _matching_element(a, ref)
            seen.add(g)
            for key in ("y", "valid", "prev_valid"):
                assert torch.equal(a[key], d4.apply_d4_target(ref[key], g)), key
            # The wind is rotated by M_g, not just moved.
            iu, iv = VECTOR_IDX
            w_ref = ref["x"][[iu, iv]].mean(dim=(-2, -1))
            w_aug = a["x"][[iu, iv]].mean(dim=(-2, -1))
            torch.testing.assert_close(w_aug, d4.matrix(g) @ w_ref)
    assert len(seen) >= 4
