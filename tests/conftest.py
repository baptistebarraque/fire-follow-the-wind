"""Shared fixtures: a tiny fake NDWS dataset, written as real TFRecords and processed by
``src/prepare_data.py``, so that the tests exercise the actual reading path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from tfrecord.writer import TFRecordWriter

from src.constants import RAW_KEYS, H, W
from src.prepare_data import prepare

# Files written: (NDWS split name, file index, number of records).
FAKE_FILES = [("train", 0, 12), ("train", 1, 8), ("eval", 0, 5), ("test", 0, 4)]
# Number of invalid wind directions injected in the first train record.
N_BAD_WIND = 100
# GRIDMET no-data band (all GRIDMET fields = 0) in the second train record: first rows.
N_GAP_ROWS = 6
GRIDMET_KEYS = ("th", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "erc")
# Offset added to the scalar channels of the eval split: it must not leak into the stats.
EVAL_OFFSET = 1000.0

_SCALARS = {  # key: (mean, std)
    "elevation": (800.0, 400.0),
    "tmmn": (280.0, 8.0),
    "tmmx": (295.0, 9.0),
    "sph": (0.007, 0.004),
    "pr": (1.5, 4.0),
    "pdsi": (0.0, 2.6),
    "erc": (40.0, 20.0),
    "NDVI": (5000.0, 2500.0),
    "population": (25.0, 150.0),
}


def to_grid(a: np.ndarray) -> np.ndarray:
    """Raw record field (4096,) -> processed layout (H, W): reshape, then flip the rows
    (raw row 0 = south, processed row 0 = north; see ``prepare_data.FLIP_ROWS``)."""
    return np.flipud(np.asarray(a).reshape(H, W))


def _fire_masks(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Previous and next fire masks with a burning square, its growth and unknown pixels."""
    prev = np.zeros((H, W), dtype=np.float32)
    r, c = rng.integers(8, H - 16, size=2)
    prev[r : r + 6, c : c + 6] = 1.0
    nxt = np.zeros_like(prev)
    nxt[r - 1 : r + 8, c - 1 : c + 9] = 1.0
    if rng.random() < 0.7:
        r0, c0 = rng.integers(0, H - 6, size=2)
        prev[r0 : r0 + 4, c0 : c0 + 5] = -1.0
    if rng.random() < 0.7:
        r0, c0 = rng.integers(0, H - 6, size=2)
        nxt[r0 : r0 + 5, c0 : c0 + 3] = -1.0
    return prev, nxt


def fake_record(
    rng: np.random.Generator, offset: float = 0.0, n_bad_wind: int = 0, gap_rows: int = 0
) -> dict:
    """One raw record ``{key: float32 array (4096,)}`` with plausible value ranges."""
    rec = {}
    for key, (mean, std) in _SCALARS.items():
        rec[key] = rng.normal(mean + offset, std, size=H * W)
    base = rng.uniform(0.0, 360.0)
    rec["th"] = (base + rng.normal(0.0, 5.0, size=H * W)) % 360.0
    rec["vs"] = np.abs(rng.uniform(1.0, 8.0) + rng.normal(0.0, 0.3, size=H * W))
    rec["th"][:n_bad_wind] = -465921.5
    for key in GRIDMET_KEYS:
        rec[key][: gap_rows * W] = 0.0
    prev, nxt = _fire_masks(rng)
    rec["PrevFireMask"], rec["FireMask"] = prev.reshape(-1), nxt.reshape(-1)
    return {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}


@dataclass
class FakeNDWS:
    raw_dir: Path
    processed_dir: Path
    records: dict[str, list[dict]]  # our split name -> raw records, in file order
    stats: dict


@pytest.fixture(scope="session")
def fake_ndws(tmp_path_factory) -> FakeNDWS:
    root = tmp_path_factory.mktemp("ndws")
    raw_dir = root / "raw" / "archive"
    raw_dir.mkdir(parents=True)
    rng = np.random.default_rng(1234)
    records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_of = {"train": "train", "eval": "val", "test": "test"}
    for ndws_split, idx, n in FAKE_FILES:
        name = f"next_day_wildfire_spread_{ndws_split}_{idx:02d}.tfrecord"
        writer = TFRecordWriter(str(raw_dir / name))
        for i in range(n):
            first_file = ndws_split == "train" and idx == 0
            rec = fake_record(
                rng,
                offset=EVAL_OFFSET if ndws_split == "eval" else 0.0,
                n_bad_wind=N_BAD_WIND if first_file and i == 0 else 0,
                gap_rows=N_GAP_ROWS if first_file and i == 1 else 0,
            )
            assert set(rec) == set(RAW_KEYS)
            writer.write({k: (v.tolist(), "float") for k, v in rec.items()})
            records[split_of[ndws_split]].append(rec)
        writer.close()
    processed_dir = root / "processed"
    stats = prepare(root / "raw", processed_dir)
    return FakeNDWS(raw_dir, processed_dir, records, stats)
