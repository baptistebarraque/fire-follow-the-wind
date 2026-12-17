"""NDWS TFRecords -> processed arrays and normalization statistics.

Usage (from the repository root)::

    python src/prepare_data.py --raw data/raw --out data/processed
    python src/prepare_data.py --raw data/raw --out data/processed --max-per-split 50  # quick try

Output, in ``--out`` (format of INIT_REPO §2.2, stored as memory-mappable ``.npy``):

* ``{split}_x.npy``: float32 (N, 12, 64, 64), ``CHANNELS`` order, **not normalized**. The
  wind is already converted to (u, v) in m/s (SPEC §3.2), the -1 of ``PrevFireMask`` are
  kept. Two defects of the raw data are repaired, with the mean of the valid pixels of the
  patch: GRIDMET no-data pixels (``fill_gridmet_gaps``) and invalid wind directions
  (``src.wind.clean_patch_wind``).
* ``{split}_y.npy``: int8 (N, 64, 64), raw ``FireMask`` in {-1, 0, 1} (-1 = unknown).
* ``norm_stats.json``: statistics computed on the **train split only** (see
  ``compute_norm_stats``), applied on the fly by ``src/dataset.py``.

**Orientation.** The raw NDWS patches have row 0 at the **south** (see ``FLIP_ROWS``): rows
are flipped so that the processed arrays have row 0 at the north, the convention of
``src/d4.py`` and ``src/wind.py``. ``scripts/check_wind.py`` checks it on the output.

``split`` is ``train``, ``val`` (the NDWS ``eval`` files) or ``test``. A training split of
about 15,000 samples weighs about 3 GB in float32: arrays are written sample by sample into
a memory map, so memory use stays bounded; ``.npy`` (unlike ``.npz``) can be opened with
``mmap_mode="r"`` by the dataset and its DataLoader workers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make ``src`` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tfrecord.reader import tfrecord_iterator, tfrecord_loader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.constants import (  # noqa: E402
    CHANNELS,
    NORM_STATS_FILE,
    PREV_FIRE_IDX,
    RAW_KEYS,
    TARGET_KEY,
    VECTOR_IDX,
    H,
    W,
)
from src.wind import clean_patch_wind  # noqa: E402

# NDWS file split name -> our split name.
SPLITS = {"train": "train", "eval": "val", "test": "test"}
# Clipping bounds of scalar channels: percentiles of the training data (as Huot et al.).
CLIP_PERCENTILES = (0.1, 99.9)
_FIRE_VALUES = (-1.0, 0.0, 1.0)
# Scalar GRIDMET channels (daily, 4 km), filled on GRIDMET no-data pixels.
GRIDMET_SCALARS = ("tmmn", "tmmx", "sph", "pr", "pdsi", "erc")
# The raw patches have row 0 at the south: flip rows to get row 0 = north. Evidence on the
# raw training data (scripts/check_wind.py, src/orientation.py): NDVI is higher on the
# slopes that face south if row 0 were north (71 % of the patches; vegetation is denser on
# north-facing slopes in the western US), and at fixed elevation tmmx decreases towards
# increasing rows (65 % of the patches; it should increase towards the south). The columns
# are not flipped (row and column reversals are tested separately).
FLIP_ROWS = True


def find_tfrecords(raw_dir: str | Path) -> dict[str, list[Path]]:
    """Find the NDWS TFRecords under ``raw_dir`` (searched recursively).

    Returns:
        ``{split: sorted list of files}`` for the splits that have files, with ``split`` in
        ``train``, ``val``, ``test`` (files named ``*_{train,eval,test}_NN.tfrecord``).
    """
    raw_dir = Path(raw_dir)
    found = {}
    for ndws_name, split in SPLITS.items():
        files = sorted(raw_dir.rglob(f"*_{ndws_name}_*.tfrecord"))
        if files:
            found[split] = files
    return found


def iter_records(path: str | Path) -> Iterator[dict[str, np.ndarray]]:
    """Iterate over the records of one TFRecord file: ``{key: float array (4096,)}`` for
    every key of ``RAW_KEYS``. A missing key raises a ``KeyError`` naming the keys found."""
    description = dict.fromkeys(RAW_KEYS, "float")
    yield from tfrecord_loader(str(path), None, description)


def count_records(path: str | Path) -> int:
    """Number of records in one TFRecord file (without decoding them)."""
    return sum(1 for _ in tfrecord_iterator(str(path)))


def _check_fire_mask(a: np.ndarray, name: str) -> None:
    if not np.isin(a, _FIRE_VALUES).all():
        bad = np.unique(a[~np.isin(a, _FIRE_VALUES)])[:5]
        raise ValueError(f"{name} has values outside {{-1, 0, 1}}: {bad}")


def fill_gridmet_gaps(fields: dict[str, np.ndarray]) -> int:
    """Fill the GRIDMET no-data pixels of one patch, in place; returns their number.

    Outside the GRIDMET domain (bands along the patch border, up to about 30 % of a patch),
    every GRIDMET field is exactly 0: ``th``, ``vs``, ``tmmn``, ``tmmx``, ``sph``, ``pr``,
    ``erc`` and almost always ``pdsi``. A temperature of 0 K is impossible, so a pixel is
    **missing** if ``tmmn == tmmx == 0``. On missing pixels:

    * each channel of ``GRIDMET_SCALARS`` equal to 0 takes the mean of the non-missing
      pixels of the patch (daily 4 km fields are smooth over a 64 km patch);
    * ``th`` is set to NaN, so that ``clean_patch_wind`` replaces the wind by the patch
      mean vector.

    A patch with no non-missing pixel is left unchanged.
    """
    missing = (fields["tmmn"] == 0) & (fields["tmmx"] == 0)
    n_missing = int(missing.sum())
    if n_missing == 0 or n_missing == missing.size:
        return 0
    ok = ~missing
    for key in GRIDMET_SCALARS:
        a = fields[key].copy()
        fill = missing & (a == 0)
        a[fill] = a[ok].mean(dtype=np.float64)
        fields[key] = a
    th = fields["th"].copy()
    th[missing] = np.nan
    fields["th"] = th
    return n_missing


def record_to_arrays(rec: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Convert one raw record into model arrays (no normalization).

    GRIDMET no-data pixels are filled with ``fill_gridmet_gaps``, then the wind (``th``,
    ``vs``) is converted to (u, v) with ``clean_patch_wind``, which also repairs the
    invalid direction pixels (interpolation artifacts).

    Rows are flipped if ``FLIP_ROWS`` (raw row 0 = south), so that row 0 is the north.
    Only the pixel layout changes: (u, v) are geographic components (east, north).

    Returns:
        ``(x, y, counts)``: ``x`` float32 (12, 64, 64) in ``CHANNELS`` order with the -1
        of ``PrevFireMask`` kept; ``y`` int8 (64, 64), raw ``FireMask`` in {-1, 0, 1};
        ``counts = {"gridmet_missing": n, "wind_repaired": m}`` (``m`` excludes the
        missing pixels).
    """
    fields = {}
    for key in RAW_KEYS:
        a = np.asarray(rec[key], dtype=np.float32)
        if a.size != H * W:
            raise ValueError(f"{key}: {a.size} values, expected {H * W}")
        fields[key] = a.reshape(H, W)
    _check_fire_mask(fields["PrevFireMask"], "PrevFireMask")
    _check_fire_mask(fields[TARGET_KEY], TARGET_KEY)

    n_missing = fill_gridmet_gaps(fields)
    fields["u"], fields["v"], n_invalid = clean_patch_wind(fields["th"], fields["vs"])
    x = np.stack([fields[c] for c in CHANNELS]).astype(np.float32, copy=False)
    y = fields[TARGET_KEY].astype(np.int8)
    if FLIP_ROWS:
        x = np.ascontiguousarray(x[:, ::-1, :])
        y = np.ascontiguousarray(y[::-1, :])
    return x, y, {"gridmet_missing": n_missing, "wind_repaired": n_invalid - n_missing}


def write_split(
    files: list[Path], out_dir: str | Path, split: str, max_samples: int | None = None
) -> dict[str, int]:
    """Convert the TFRecords of one split into ``{split}_x.npy`` and ``{split}_y.npy``.

    Samples are written one by one into memory maps under temporary names, which are
    renamed at the end: an interrupted run never leaves a truncated file behind.

    Returns:
        ``{"n_samples": N, "gridmet_missing_pixels": n, "wind_repaired_pixels": m}``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = sum(count_records(f) for f in files)
    if max_samples is not None:
        n = min(n, max_samples)
    if n == 0:
        raise ValueError(f"split {split!r}: no records in {[str(f) for f in files]}")

    paths = {k: out_dir / f"{split}_{k}.npy" for k in ("x", "y")}
    tmp = {k: out_dir / f"{split}_{k}.partial.npy" for k in ("x", "y")}
    open_memmap = np.lib.format.open_memmap
    xs = open_memmap(tmp["x"], mode="w+", dtype=np.float32, shape=(n, len(CHANNELS), H, W))
    ys = open_memmap(tmp["y"], mode="w+", dtype=np.int8, shape=(n, H, W))

    i, missing, repaired = 0, 0, 0
    with tqdm(total=n, desc=split, unit="sample") as bar:
        for path in files:
            for rec in iter_records(path):
                if i >= n:
                    break
                xs[i], ys[i], counts = record_to_arrays(rec)
                missing += counts["gridmet_missing"]
                repaired += counts["wind_repaired"]
                i += 1
                bar.update()
            if i >= n:
                break
    xs.flush()
    ys.flush()
    del xs, ys  # close the memory maps before renaming (required on Windows)
    for k in ("x", "y"):
        os.replace(tmp[k], paths[k])
    return {"n_samples": n, "gridmet_missing_pixels": missing, "wind_repaired_pixels": repaired}


def _mean_std(a: np.ndarray, chunk: int = 1 << 22) -> tuple[float, float]:
    """Mean and standard deviation of a flat array, accumulated in float64 by chunks."""
    flat = a.reshape(-1)
    mean = float(flat.mean(dtype=np.float64))
    sq = 0.0
    for start in range(0, flat.size, chunk):
        d = flat[start : start + chunk].astype(np.float64) - mean
        sq += float(d @ d)
    return mean, float(np.sqrt(sq / flat.size))


def compute_norm_stats(x_train: np.ndarray) -> dict:
    """Normalization statistics of the training inputs ``x_train`` (N, 12, H, W), raw.

    * Scalar channels (all but u, v and ``PrevFireMask``): clipping bounds ``clip_min``,
      ``clip_max`` = percentiles ``CLIP_PERCENTILES``, then ``mean`` and ``std`` of the
      **clipped** values. A constant channel gets ``std = 1``.
    * Wind: **one** scale shared by u and v (per-component statistics would break the D4
      equivariance). ``wind_max`` = percentile 99.9 of the speed ``|(u, v)|``;
      ``wind_scale`` = root mean square of the speed clipped at ``wind_max``. No centering:
      a mean wind vector would not be rotation invariant.
    * ``PrevFireMask`` is not normalized (it stays a {0, 1} mask, initial state of the
      Huygens module).

    Works channel by channel: memory use is a few copies of one channel.
    """
    iu, iv = VECTOR_IDX
    scalar = {}
    for c, name in enumerate(CHANNELS):
        if c in (iu, iv, PREV_FIRE_IDX):
            continue
        a = np.array(x_train[:, c], dtype=np.float32)  # copy: never modify the input
        lo, hi = (float(q) for q in np.percentile(a, CLIP_PERCENTILES))
        np.clip(a, lo, hi, out=a)
        mean, std = _mean_std(a)
        scalar[name] = {
            "clip_min": lo,
            "clip_max": hi,
            "mean": mean,
            "std": std if std > 1e-12 else 1.0,
        }
        del a

    speed = np.hypot(np.asarray(x_train[:, iu], dtype=np.float32),
                     np.asarray(x_train[:, iv], dtype=np.float32))
    wind_max = float(np.percentile(speed, CLIP_PERCENTILES[1]))
    np.minimum(speed, wind_max, out=speed)
    wind_scale = float(np.sqrt(np.mean(np.square(speed, dtype=np.float64))))
    return {
        "channels": list(CHANNELS),
        "clip_percentiles": list(CLIP_PERCENTILES),
        "scalar": scalar,
        "wind_max": wind_max,
        "wind_scale": wind_scale if wind_scale > 1e-12 else 1.0,
    }


def prepare(raw_dir: str | Path, out_dir: str | Path, max_per_split: int | None = None) -> dict:
    """Write every split found under ``raw_dir`` and ``norm_stats.json`` into ``out_dir``.

    Returns the content of ``norm_stats.json``.
    """
    out_dir = Path(out_dir)
    files = find_tfrecords(raw_dir)
    if "train" not in files:
        raise FileNotFoundError(f"no *_train_*.tfrecord file under {raw_dir}")

    info = {split: write_split(files[split], out_dir, split, max_per_split) for split in files}
    x_train = np.load(out_dir / "train_x.npy", mmap_mode="r")
    stats = compute_norm_stats(x_train)
    del x_train
    for key in ("n_samples", "gridmet_missing_pixels", "wind_repaired_pixels"):
        stats[key] = {split: v[key] for split, v in info.items()}
    with open(out_dir / NORM_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="NDWS TFRecords -> processed .npy + norm_stats.json")
    p.add_argument("--raw", type=Path, default=Path("data/raw"), help="folder with the TFRecords")
    p.add_argument("--out", type=Path, default=Path("data/processed"), help="output folder")
    p.add_argument("--max-per-split", type=int, default=None,
                   help="keep only the first N samples of each split (quick try)")
    args = p.parse_args(argv)

    stats = prepare(args.raw, args.out, args.max_per_split)
    print(f"written to {args.out}")
    for split, n in stats["n_samples"].items():
        size = sum((args.out / f"{split}_{k}.npy").stat().st_size for k in ("x", "y"))
        print(f"  {split:5s}: {n:6d} samples, {size / 2**30:.2f} GiB, "
              f"{stats['gridmet_missing_pixels'][split]} GRIDMET no-data pixels filled, "
              f"{stats['wind_repaired_pixels'][split]} invalid wind pixels repaired")
    print(f"  wind_scale {stats['wind_scale']:.3f} m/s, wind_max {stats['wind_max']:.3f} m/s")


if __name__ == "__main__":
    main()
