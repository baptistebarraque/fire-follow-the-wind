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
├── scripts/          checks, figures, Kaggle notebooks (kaggle_*.ipynb)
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
python src/train.py --ablation configs/ablation_k.yaml --skip-done  # propagation range K
python src/train.py --ablation configs/weight_decay.yaml --skip-done  # choice of the weight decay
```

The ablation runs fraction by fraction, the cheapest first. Each fraction runs every model
at seed 0, then seed 1, then seed 2, so a sweep cut short still holds complete comparisons.
The 10 % and 25 % fractions cost about a quarter of the sweep. `--only KEY=V1,V2` keeps a
part of the sweep (repeatable, e.g. `--only model.name=equi,equi_huygens`). `--max-hours H`
starts no new run after H hours, so that a time-limited GPU session ends cleanly; the same
command with `--skip-done` then resumes.

`configs/ablation_k.yaml` varies the propagation range of `unet_huygens` at 100 % of the
data: K = 8, 16, 32 steps × 3 seeds. With K steps, the fire reaches pixels at most K away
(8-neighborhood): 73 % of the validation fire pixels of day J+1 lie within 8 pixels of the
day-J fire, 89 % within 16, about 98 % within 32. The question is whether the recall gained
at K = 32 beats the false positives of a wider spread (compare the AUC-PR). The K = 16 runs
are those of the main ablation: run in the same state, `--skip-done` does not repeat them.
Result (validation AUC-PR, 3 seeds): 0.259 ± 0.002 at K = 8, 0.285 ± 0.003 at K = 16,
0.270 ± 0.010 at K = 32; K = 16 stays. Figures: `python scripts/plot_ablation_k.py`.

`configs/weight_decay.yaml` chooses the weight decay before the main ablation, like the
loss: `unet` and `unet_huygens` at 100 %, seed 0, weight decay 1e-4 (current), 1e-2 and
1e-1. In the K ablation, `unet_huygens` peaked at epochs 6–13 of 30 and then lost about
0.06 of validation AUC-PR while its train loss kept falling. The question is whether a
stronger penalty raises the best AUC-PR without hurting `unet`. The two 1e-4 runs come
from the K ablation and the main ablation (`--skip-done`).
Result (best validation AUC-PR, seed 0): `unet` 0.307 / 0.305 / 0.303 and `unet_huygens`
0.293 / 0.290 / 0.288 at 1e-4 / 1e-2 / 1e-1: no gain, the weight decay stays at 1e-4
(a likely reason: the convolutions are followed by BatchNorm, which makes their output invariant to the
scale of their weights: the L2 penalty barely constrains the model). `unet` overfits too,
earlier (best epoch 3–6, 0.215 at epoch 30) than `unet_huygens` (10–12, 0.233). The same
`unet_huygens` run made twice (same config and seed) gave 0.285 and 0.293: GPU
non-determinism alone moves the AUC-PR by about 0.01. Figure:
`python scripts/plot_weight_decay.py`.

The sweep takes about 160 h on a laptop CPU: it runs on a Kaggle GPU (see
[Training on Kaggle](#training-on-kaggle-gpu)). `--skip-done` skips every run already
finished with the same config. A run counts as finished when its line is in
`out.metrics_csv` and its `config.yaml` is in `out.dir`, so keep the CSV and the `runs/`
folder together. Paths, device, workers and `in_memory` do not count, so a run done
locally is recognized on a GPU server. An interrupted run starts again from epoch 1.

Each run writes `runs/<run_name>/` (`config.yaml`, `history.csv`, `best.pt`) and appends one
line to `results/metrics.csv`. The best epoch is chosen on the validation AUC-PR, and the F1
threshold is tuned on validation.

**Loss.** Every model is trained with the masked BCE, `pos_weight = 3` (the default of
`configs/base.yaml`). It was chosen by the loss comparison (`configs/loss_comparison.yaml`,
results in `results/loss_comparison.csv`, figures from `scripts/plot_loss_comparison.py`).
All six losses rank the pixels equally well, within seed noise. BCE `pos_weight = 3` has the
best mean, by far the smallest seed variance, and a calibration that the focal losses and
`pos_weight = 10` do not reach. Details: SPEC §5.4.

**Budget and optimization** (`configs/base.yaml`, chosen from the loss comparison runs,
whose best epoch fell between 22 and 30 out of 30 at 25 % of the data):

- `train.min_steps = 1740`: the number of epochs (`train.epochs = 30`) is raised so that
  every run makes at least 1740 optimizer steps, i.e. 30 epochs at 25 % and 100 %, but 76
  at 10 % (23 batches per epoch instead of 58). Without it the 10 % runs would be compared
  before they converge. This adds about 15 % to the sweep.
- `train.scheduler = cosine`: AdamW with the learning rate decayed from 1e-3 to 0 over
  the run, step by step. With a constant rate, the validation AUC-PR moved by ±0.02–0.03
  from one epoch to the next, as much as the gaps between models. `history.csv` has an
  `lr` column.
- `model.logit_bias_init = -3.4` (`unet`, `equi`): the logit head starts at the best
  constant prediction under the loss, log(3 r / (1 − r)) with r = 1.1 % fire pixels in the
  train split, instead of p = 0.5. The initial loss falls from 0.70 to 0.21.
- `model.e_init = 0.75` (Huygens models): the extinction starts at 0.75 everywhere
  instead of 0.1, since 74 % of the day-J fire pixels are out at J+1. With 0.1 the
  untrained Huygens models kept 90 % of the fire burning: initial validation loss 0.41,
  against 0.17 for `unet`, and half its AUC-PR after one epoch of the Kaggle benchmark
  (0.13 against 0.26). With e = 0.75 the initial validation loss falls to 0.31. The rest
  of the gap is structural, not a matter of initialization: 12 % of the validation fire
  pixels (8 % in train) are out of reach of the propagation (more than K = 16 pixels from
  the day-J fire, and no spontaneous ignition). Their logit is clamped at −30: about half
  of the initial loss, with no gradient. Model selection uses the AUC-PR, not the loss.

These keys are part of the config: runs made before them (the loss comparison) are not
taken as finished by `--skip-done`.

## Training on Kaggle (GPU)

Two notebooks in `scripts/`, which clone the repository from GitHub: the branch `main` by
default (parameter `BRANCH`), so **push and merge before running them**. The logic is in
`src/kaggle_utils.py` (tested locally).

**Kaggle constraints** (checked in December 2026):

- A saved version (*Save Version → Save & Run All*) must finish within **12 h**. Past that
  limit the output upload is only best effort ([Kaggle staff](https://www.kaggle.com/discussions/product-feedback/532451),
  [docs](https://www.kaggle.com/docs/notebooks)). `HARD_STOP_HOURS = 11.5` kills the script
  before, and `MAX_HOURS` starts no run that could not end in time.
- Only `/kaggle/working` is kept (up to 20 GB), as the output of the version.
- The output of a notebook can be attached as an input of another notebook, or of the
  same notebook: *Add Input → Your Work → Notebooks*, files read-only under
  `/kaggle/input`. This chaining is documented by the community, not in the official
  docs, and the input points to the **latest successful version**; the output of a
  version stopped at the limit may not be usable ([forum](https://www.kaggle.com/discussions/product-feedback/207936),
  [example](https://github.com/YounesToukal/kaggle-multi-gpu-training-resume)). Fallback:
  in the output tab of a version, *New Dataset*, then attach that dataset instead.
- GPU quota: about 30 h per week and per account.

**1. Data, once: `scripts/kaggle_prepare.ipynb`.** *Create → New Notebook → File → Import
Notebook* (upload the file). Settings: Accelerator *None*, Internet *on*; input: dataset
`fantineh/next-day-wildfire-spread`. *Save & Run All*. It runs `prepare_data.py` into
`/kaggle/working/processed` (about 3.5 GB) and checks the split sizes.

**2. Sweep: `scripts/kaggle_train.ipynb`.** Import it the same way. Settings: Accelerator
*GPU* (P100 if offered; with T4 x2 only one GPU is used), Internet *on*; input: the
output of `kaggle_prepare`. The first cell holds the parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `MODE` | `benchmark` | `benchmark`, `train` or `evaluate` |
| `ONLY` | `[]` | part of the sweep, as `train.py --only`, e.g. `["data.fraction=0.1,0.25"]` |
| `MAX_HOURS` | 8.0 | `train`: no new run after this many hours of session |
| `HARD_STOP_HOURS` | 11.5 | every mode: the script is killed after this many hours |
| `RUN_PERSISTENCE` | `True` | `train`: also the persistence baseline (seconds, once) |
| `EQUIVARIANCE_TEST` | `True` | `evaluate`: also the D4 equivariance test |

Every version restores the state of the previous ones (every `metrics.csv` under
`/kaggle/input`, merged, with the folders of their finished runs), runs, then leaves the
merged state in its output: `metrics.csv`, `runs/`, `logs/`. `train.py` gets the overrides
`data.dir` (found under `/kaggle/input`), `out.dir`, `out.metrics_csv`,
`data.in_memory=true`, `train.num_workers=4`, `train.device=cuda`, none of which counts
for `--skip-done`: a run finished locally is skipped on Kaggle, and the reverse.

1. **Version 1, `MODE = "benchmark"`**: one epoch of each model at 100 % (outputs in
   `benchmark/`, kept apart from the sweep). It prints the hours per run and fraction, the
   total, the `MAX_HOURS` that leaves room for the longest run, and the number of versions
   the sweep needs (`benchmark/plan.txt`).
2. **Versions 2, 3, …, `MODE = "train"`** with that `MAX_HOURS`. From the second training
   version on, add the output of `kaggle_train` itself as an input. Before each new
   version, check in the input panel that it points to the last successful version: the
   start of the log prints the restored state (`restored: {...}`, table of finished
   runs). A run cut off by `HARD_STOP_HOURS` is removed and restarts in the next version
   (then lower `MAX_HOURS`). Errors do not stop the notebook, so that the state reaches
   the output: they are listed at the end.
3. **Last version, `MODE = "evaluate"`**: `test_metrics.csv` and `equivariance.csv` for
   every finished run, written anew (not carried to later versions).

**Where the results are.** Nothing is pushed to GitHub and no dataset is created: the
output of each version is attached to that version of the notebook (*Output* tab of the
version, also the log of the run). **Back to the repository**: download the output of the
last version into `results/kaggle/` (*Download All* in the *Output* tab, or
`kaggle kernels output <user>/<notebook-slug> -p results/kaggle` with the Kaggle CLI);
`runs/` is ignored by git, the CSV files are tracked:

```bash
python src/visualize.py curves --csv results/kaggle/metrics.csv
python src/visualize.py curves --csv results/kaggle/test_metrics.csv --split test
python src/visualize.py fields results/kaggle/runs/<run_name> --override data.dir=data/processed
python src/train.py --ablation configs/ablation.yaml --skip-done \
    --override out.dir=results/kaggle/runs --override out.metrics_csv=results/kaggle/metrics.csv
```

The runs keep the Kaggle data path: `--override data.dir` points them to the local data
(`evaluate.py` and `visualize.py fields`). The last line resumes the sweep locally.
`tests/test_kaggle_utils.py` covers the restore, the cleanup and the hard stop.

## Evaluation and figures

```bash
python src/evaluate.py "runs/unet_bce-w3.0_*"                      # test split -> results/test_metrics.csv
python src/evaluate.py runs/<run_name> --equivariance-test         # + D4 test -> results/equivariance.csv
python src/evaluate.py --config configs/equi.yaml --equivariance-test --double   # untrained model
python src/evaluate.py "results/kaggle/runs/*" --override data.dir=data/processed  # runs trained elsewhere
python src/visualize.py curves                                     # results/figures/data_curves_val.png
python src/visualize.py curves --csv results/test_metrics.csv --split test
python src/visualize.py fields runs/<run_name>                     # results/figures/fields_<run>_test.png
```

`evaluate.py` scores the best checkpoint of each run on the test split at the F1 threshold
tuned on validation (nothing is tuned on the test split). The equivariance test measures
`|P(model(g.x)) - g.P(model(x))|` over the 8 elements of D4. It is about 1e-7 in float32
(1e-15 in float64) for `equi` and `equi_huygens`, and not zero for the U-Net, even
trained with D4 augmentation. Quote the run patterns: they are expanded by the script,
also under Windows. A run keeps the data path of the machine it was trained on:
`--override` changes it, and only the keys that do not change the results (data folder,
`in_memory`, device, workers) are accepted on a trained run. `visualize.py curves` plots
a metric against the training fraction, one line per model (mean and min-max over seeds), with the gain over the U-Net at the same
seed. `visualize.py fields` shows, for distinct fires of the split: the input, R(x) and
w(x) for a Huygens model, and the predicted probability.

## Tests

```bash
pytest
```
