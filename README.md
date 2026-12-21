# Fire Follows the Wind

**Wind-Equivariant Networks with Differentiable Huygens Propagation for Wildfire Spread Prediction**

Deep Learning course project (3A MDS, CentraleSupélec, 2026-2027).

The goal is to predict the next-day fire mask from the current fire, terrain, vegetation and weather. We build two pieces of physical knowledge into the architecture :

- equivariance to the dihedral group D4 (90° rotations and reflections), with wind treated as a vector field;
- a differentiable fire-spread module based on Huygens' principle.

## Data

*Next Day Wildfire Spread* dataset (Huot et al., 2022), available on [Kaggle](https://www.kaggle.com/fantineh/next-day-wildfire-spread) as TFRecords. Put the files in `data/raw/` (any sub-folder); they are not tracked by git.

### Preparation

```bash
python src/prepare_data.py --raw data/raw --out data/processed   # about 3.7 GB written
python scripts/check_wind.py                                     # wind and orientation check
```

`prepare_data.py` writes, for each split (`train`, `val` = NDWS `eval`, `test`):

| File | dtype | Shape | Content |
|---|---|---|---|
| `{split}_x.npy` | float32 | (N, 12, 64, 64) | inputs in `CHANNELS` order, **not normalized**, wind as (u, v) in m/s, `PrevFireMask` with its −1 |
| `{split}_y.npy` | int8 | (N, 64, 64) | raw `FireMask` in {−1, 0, 1} (−1 = unknown) |

plus `norm_stats.json`, computed on the train split only: clipping bounds (0.1 / 99.9 percentiles), mean and std after clipping for each scalar channel, and **one** `wind_scale` / `wind_max` shared by u and v (per-component statistics would break the D4 equivariance). Splits: 14,979 / 1,877 / 1,689 samples.

**Orientation.** The raw NDWS patches have row 0 at the **south**; `prepare_data.py` flips the rows so that the processed arrays have row 0 at the north, the convention of `src/d4.py` and `src/wind.py` (only the pixel layout changes, (u, v) are geographic components). `scripts/check_wind.py` checks it on the processed data with two physical signals (`src/orientation.py`), positive when row 0 is the north: vegetation (NDVI) is denser on north-facing slopes (positive in 71 % of the training patches) and, at fixed elevation, the maximum temperature increases towards the south (+0.0066 K per row, positive in 65 %, close to the expected +0.005). The fire spread itself is not a usable check: in NDWS the next-day growth barely follows the daily 4 km wind (downwind and upwind ignition rates are equal on average). Figures: `results/figures/wind_check.png`, `results/figures/orientation_check.png`.

Two defects of the raw data are repaired, both with the mean of the valid pixels of the same patch (daily 4 km weather is almost uniform over a 64 km patch); the counts are stored in `norm_stats.json`:

- **GRIDMET no-data** (0.36 % of the training pixels, bands along the patch border): every GRIDMET field is exactly 0, detected by `tmmn == tmmx == 0`;
- **invalid wind directions** (interpolation artifacts, `th` far outside [0, 360]); negative speeds are clipped to 0.

`src/dataset.py` normalizes on the fly. `NDWSDataset(data_dir, split, fraction=..., augment_d4=..., seed=...)` returns `{x, y, valid, prev_valid}`: `y` is in {0, 1}, `valid` is `False` where `FireMask == −1`, the `PrevFireMask` channel stays in {0, 1} (it is the initial state of the Huygens module; its unknown pixels are set to 0 and flagged by `prev_valid`). `fraction` subsamples deterministically, with nested subsets for a given seed. The D4 augmentation rotates the wind vectors with the image. `FakeDataset` produces the same format without data.

## Installation

Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Repository layout

```
├── configs/          experiment configs (YAML)
├── data/             raw/, processed/, synthetic/ (not tracked)
├── src/              source code
│   └── models/
├── tests/            unit tests (pytest)
├── notebooks/        exploration
├── results/          metrics and figures
├── poster/
└── report/
```

## Training

One script for every model (`src/train.py`). `configs/base.yaml` holds every key with its
default value; the other configs only override what changes.

```bash
python src/train.py --config configs/dummy.yaml --dry-run      # smoke test (2 batches, CPU)
python src/train.py --config configs/persistence.yaml          # baseline, evaluation only
python src/train.py --config configs/unet.yaml
python src/train.py --config configs/unet.yaml --override loss.name=focal --override seed=1
python src/train.py --ablation configs/loss_comparison.yaml    # choice of the loss
python src/train.py --ablation configs/ablation.yaml           # models x fractions x seeds
python src/train.py --ablation configs/ablation.yaml --skip-done   # resume: skip finished runs
python src/train.py --ablation configs/ablation.yaml --only data.fraction=0.1,0.25 --skip-done --max-hours 10
```

The ablation runs fraction by fraction, the cheapest first. Each fraction runs every model
at seed 0, then seed 1, then seed 2, so a sweep cut short still holds complete comparisons.
The 10 % and 25 % fractions cost about a quarter of the sweep. `--only KEY=V1,V2` keeps a
part of the sweep (repeatable, e.g. `--only model.name=equi,equi_huygens`). `--max-hours H`
starts no new run after H hours, so that a time-limited GPU session ends cleanly; the same
command with `--skip-done` then resumes.

`--skip-done` skips every run already finished with the same config. A run counts as
finished when its line is in `out.metrics_csv` and its `config.yaml` is in `out.dir`, so
keep the CSV and the `runs/` folder together. Paths, device, workers and `in_memory` do
not count, so a run done locally is recognized on a GPU server. An interrupted run starts
again from epoch 1.

Each run writes `runs/<run_name>/` (`config.yaml`, `history.csv`, `best.pt`) and appends one
line to `results/metrics.csv`. The best epoch is chosen on the validation AUC-PR, and the F1
threshold is tuned on validation.

**Loss.** Every model is trained with the masked BCE, `pos_weight = 3` (the default of
`configs/base.yaml`). It was chosen by the loss comparison (`configs/loss_comparison.yaml`,
results in `results/loss_comparison.csv`, figures from `scripts/plot_loss_comparison.py`).
All six losses rank the pixels equally well, within seed noise. BCE `pos_weight = 3` has the
best mean, by far the smallest seed variance, and a calibration that the focal losses and
`pos_weight = 10` do not reach. Details: SPEC §5.4.

## Evaluation and figures

```bash
python src/evaluate.py "runs/unet_bce-w3.0_*"                      # test split -> results/test_metrics.csv
python src/evaluate.py runs/<run_name> --equivariance-test         # + D4 test -> results/equivariance.csv
python src/evaluate.py --config configs/equi.yaml --equivariance-test --double   # untrained model
python src/visualize.py curves                                     # results/figures/data_curves_val.png
python src/visualize.py curves --csv results/test_metrics.csv --split test
python src/visualize.py fields runs/<run_name>                     # results/figures/fields_<run>_test.png
```

`evaluate.py` scores the best checkpoint of each run on the test split at the F1 threshold
tuned on validation (nothing is tuned on the test split). The equivariance test measures
`|P(model(g.x)) - g.P(model(x))|` over the 8 elements of D4. It is about 1e-7 in float32
(1e-15 in float64) for `equi` and `equi_huygens`, and not zero for the U-Net, even
trained with D4 augmentation. Quote the run patterns: they are expanded by the script,
also under Windows. `visualize.py curves` plots a metric against the training fraction, one
line per model (mean and min-max over seeds), with the gain over the U-Net at the same
seed. `visualize.py fields` shows, for distinct fires of the split: the input, R(x) and
w(x) for a Huygens model, and the predicted probability.

## Tests

```bash
pytest
```
