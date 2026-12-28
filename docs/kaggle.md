# Training on Kaggle (GPU)

Two notebooks in `scripts/`, which clone the repository from GitHub: the branch `main` by
default (parameter `BRANCH`), so **push and merge before running them**. The logic is in
`src/kaggle_utils.py` (tested locally).

The sweep would take about 160 h on a laptop CPU. The 63 runs reported in the README took
16 h of training on one NVIDIA T4.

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
