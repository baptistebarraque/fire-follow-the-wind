"""PyTorch datasets: processed NDWS data and a fake dataset (INIT_REPO §2.2, §3.4).

Every sample is a dict:

=============  =======  ============  ==================================================
key            dtype    shape         content
=============  =======  ============  ==================================================
``x``          float32  (12, 64, 64)  normalized inputs, ``CHANNELS`` order
``y``          float32  (64, 64)      next-day fire in {0, 1} (unknown -1 set to 0)
``valid``      bool     (64, 64)      ``False`` where ``FireMask == -1``
``prev_valid`` bool     (64, 64)      ``False`` where ``PrevFireMask == -1``
=============  =======  ============  ==================================================

``PrevFireMask`` (channel ``PREV_FIRE_IDX`` of ``x``) is kept in {0, 1}: it is also the
initial state m0 of the Huygens module, which needs a probability. Its unknown pixels (-1)
are set to 0 (not burning); ``prev_valid`` keeps track of them, e.g. to exclude them from
the metrics on pixels that change state. ``valid`` only depends on ``FireMask``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src import d4
from src.constants import CHANNELS, NORM_STATS_FILE, PREV_FIRE_IDX, VECTOR_IDX, H, W

# --------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------


def load_norm_stats(norm_stats: dict | str | Path) -> dict:
    """Read (if needed) and check normalization statistics written by ``prepare_data``.

    Raises ``ValueError`` if the channel order differs from ``CHANNELS`` or if a scalar
    channel has no statistics.
    """
    if not isinstance(norm_stats, dict):
        with open(norm_stats, encoding="utf-8") as f:
            norm_stats = json.load(f)
    if norm_stats.get("channels") != CHANNELS:
        raise ValueError(f"norm_stats channels {norm_stats.get('channels')} != {CHANNELS}")
    iu, iv = VECTOR_IDX
    expected = {c for i, c in enumerate(CHANNELS) if i not in (iu, iv, PREV_FIRE_IDX)}
    if set(norm_stats["scalar"]) != expected:
        raise ValueError(f"norm_stats scalar channels {sorted(norm_stats['scalar'])} "
                         f"!= {sorted(expected)}")
    return norm_stats


def normalize_x(x_raw: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize raw inputs ``(..., 12, H, W)`` (``CHANNELS`` order); returns a float32 copy.

    * Scalar channels: clipped to ``[clip_min, clip_max]``, then standardized.
    * Wind (u, v): the **norm** is clipped at ``wind_max`` (the direction is kept, so the
      operation commutes with D4), then both components are divided by the same
      ``wind_scale``.
    * ``PrevFireMask``: ``1`` where it equals 1, else ``0`` (unknown -1 -> 0).
    """
    x = np.array(x_raw, dtype=np.float32, copy=True)
    for name, s in stats["scalar"].items():
        ch = x[..., CHANNELS.index(name), :, :]  # view: modified in place
        np.clip(ch, s["clip_min"], s["clip_max"], out=ch)
        ch -= s["mean"]
        ch /= s["std"]

    iu, iv = VECTOR_IDX
    speed = np.hypot(x[..., iu, :, :], x[..., iv, :, :])
    factor = np.minimum(1.0, stats["wind_max"] / np.maximum(speed, 1e-12)) / stats["wind_scale"]
    x[..., iu, :, :] *= factor
    x[..., iv, :, :] *= factor

    x[..., PREV_FIRE_IDX, :, :] = x[..., PREV_FIRE_IDX, :, :] == 1.0
    return x


# --------------------------------------------------------------------------------------
# Samples and D4 augmentation
# --------------------------------------------------------------------------------------


def make_sample(x: np.ndarray, y_raw: np.ndarray, prev_valid: np.ndarray) -> dict:
    """Build the sample dict from normalized ``x`` (12, H, W), the raw target ``y_raw``
    (H, W) in {-1, 0, 1} and the boolean mask ``prev_valid`` (H, W)."""
    return {
        "x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        "y": torch.from_numpy((y_raw == 1).astype(np.float32)),
        "valid": torch.from_numpy(y_raw != -1),
        "prev_valid": torch.from_numpy(np.ascontiguousarray(prev_valid, dtype=bool)),
    }


def augment_sample(sample: dict, g: int) -> dict:
    """Apply the D4 element ``g`` to a sample: ``x`` through ``d4.apply_d4`` (which also
    rotates the (u, v) vectors), the masks through ``d4.apply_d4_target``."""
    out = {"x": d4.apply_d4(sample["x"], g).contiguous()}
    for key in ("y", "valid", "prev_valid"):
        out[key] = d4.apply_d4_target(sample[key], g).contiguous()
    return out


def _random_element() -> int:
    """Random D4 element from the torch RNG (seeded per worker by the DataLoader)."""
    return int(torch.randint(d4.ORDER, (1,)).item())


def subset_size(n: int, fraction: float) -> int:
    """Size of the subset kept by ``subsample_indices``: ``round(fraction * n)``, at least 1."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    return max(1, round(fraction * n))


def subsample_indices(n: int, fraction: float, seed: int) -> np.ndarray:
    """Deterministic subset of ``range(n)`` of size ``subset_size(n, fraction)``, sorted.
    Subsets are nested for a given seed: the 10 % subset is included in the 25 % one,
    which is included in the full set."""
    k = subset_size(n, fraction)
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[:k])


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------


class NDWSDataset(Dataset):
    """Processed NDWS split (``{split}_x.npy``, ``{split}_y.npy`` from ``prepare_data``).

    Args:
        data_dir: folder written by ``src/prepare_data.py``.
        split: ``train``, ``val`` or ``test``.
        norm_stats: statistics dict or path; default ``data_dir/norm_stats.json``.
        fraction: deterministic subsampling (see ``subsample_indices``), for the data
            fraction ablation; the kept sample indices are in ``self.indices``.
        augment_d4: apply a random D4 element to every sample (rotating the wind too).
        seed: seed of the subsampling.
        in_memory: load the kept samples in RAM instead of reading them through a memory
            map (faster when RAM allows, e.g. on a GPU server).

    The memory maps are opened lazily, at the first access and again in every DataLoader
    worker: a pickled dataset carries the paths, not the arrays.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        norm_stats: dict | str | Path | None = None,
        fraction: float = 1.0,
        augment_d4: bool = False,
        seed: int = 0,
        in_memory: bool = False,
    ) -> None:
        data_dir = Path(data_dir)
        self.x_path = data_dir / f"{split}_x.npy"
        self.y_path = data_dir / f"{split}_y.npy"
        self.stats = load_norm_stats(data_dir / NORM_STATS_FILE if norm_stats is None
                                     else norm_stats)
        self.augment_d4 = augment_d4
        self.in_memory = in_memory

        x = np.load(self.x_path, mmap_mode="r")
        y = np.load(self.y_path, mmap_mode="r")
        if x.shape[1:] != (len(CHANNELS), H, W) or y.shape != (x.shape[0], H, W):
            raise ValueError(f"unexpected shapes {x.shape}, {y.shape} in {data_dir}")
        self.indices = subsample_indices(x.shape[0], fraction, seed)
        if in_memory:
            self._x, self._y = x[self.indices], y[self.indices]  # copies in RAM
            self._rows = np.arange(len(self.indices))
        else:
            self._x = self._y = None
            self._rows = self.indices
        del x, y

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if not self.in_memory:
            state["_x"] = state["_y"] = None  # reopened lazily by the worker
        return state

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
            self._y = np.load(self.y_path, mmap_mode="r")
        return self._x, self._y

    def __getitem__(self, i: int) -> dict:
        x_all, y_all = self._arrays()
        row = self._rows[i]
        x_raw = np.asarray(x_all[row])
        sample = make_sample(
            normalize_x(x_raw, self.stats),
            np.asarray(y_all[row]),
            x_raw[PREV_FIRE_IDX] != -1,
        )
        if self.augment_d4:
            sample = augment_sample(sample, _random_element())
        return sample


def _shift(mask: np.ndarray, d_row: int, d_col: int) -> np.ndarray:
    """Shift a 2D mask by (d_row, d_col) pixels, filling with zeros (no wrap-around)."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    src_r = slice(max(0, -d_row), h - max(0, d_row))
    src_c = slice(max(0, -d_col), w - max(0, d_col))
    dst_r = slice(max(0, d_row), h - max(0, -d_row))
    dst_c = slice(max(0, d_col), w - max(0, -d_col))
    out[dst_r, dst_c] = mask[src_r, src_c]
    return out


class FakeDataset(Dataset):
    """Random samples in the format of ``NDWSDataset``, for the dry run, the CI and tests.

    Each sample (deterministic given ``seed`` and its index) has normalized Gaussian scalar
    channels, a wind uniform over the patch, an initial fire made of small squares, and a
    target equal to the initial fire grown by one pixel downwind. Some pixels of the target
    and of the initial fire are unknown, to exercise ``valid`` and ``prev_valid``.
    """

    def __init__(self, n: int = 64, seed: int = 0, augment_d4: bool = False) -> None:
        self.n = n
        self.seed = seed
        self.augment_d4 = augment_d4

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < self.n:
            raise IndexError(i)
        rng = np.random.default_rng([self.seed, i])
        x = rng.standard_normal((len(CHANNELS), H, W)).astype(np.float32)

        angle = rng.uniform(0.0, 2.0 * np.pi)
        speed = rng.uniform(0.3, 2.0)
        u, v = speed * np.cos(angle), speed * np.sin(angle)
        iu, iv = VECTOR_IDX
        x[iu], x[iv] = u, v

        prev = np.zeros((H, W), dtype=np.float32)
        for _ in range(rng.integers(1, 4)):
            r, c = rng.integers(4, H - 8, size=2)
            size = rng.integers(2, 6)
            prev[r : r + size, c : c + size] = 1.0
        # One pixel downwind: d_col = +u, d_row = -v (row 0 = north).
        d_col, d_row = int(np.rint(np.cos(angle))), int(np.rint(-np.sin(angle)))
        y_raw = np.maximum(prev, _shift(prev, d_row, d_col)).astype(np.int8)
        prev_valid = np.ones((H, W), dtype=bool)
        if rng.random() < 0.5:
            r, c = rng.integers(0, H - 8, size=2)
            y_raw[r : r + 6, c : c + 6] = -1
        if rng.random() < 0.3:
            r, c = rng.integers(0, H - 8, size=2)
            prev[r : r + 4, c : c + 4] = 0.0  # unknown initial fire -> 0, as in NDWSDataset
            prev_valid[r : r + 4, c : c + 4] = False
        x[PREV_FIRE_IDX] = prev

        sample = make_sample(x, y_raw, prev_valid)
        if self.augment_d4:
            sample = augment_sample(sample, _random_element())
        return sample
