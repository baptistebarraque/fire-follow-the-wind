# Does Fire Follow the Wind?

**Equivariant Networks with Differentiable Huygens Propagation for Wildfire Spread Prediction**

Baptiste Barraqué and Julien Bertaina. Deep Learning course project (3A MDS), CentraleSupélec, Université Paris-Saclay, 2026-2027.

[**Poster (PDF)**](poster/poster.pdf)

We predict tomorrow's wildfire from today's fire, terrain, weather and vegetation, on the *Next Day Wildfire Spread* dataset [1]. We add two pieces of physics to a U-Net and measure what each one brings:

- **A**: symmetry under 90° rotations and reflections (the group D4), built into the network or learned by data augmentation;
- **B**: a differentiable fire-spread layer based on Huygens' principle.

## Results

AUC-PR on the test split, mean ± standard deviation over 3 seeds:

| Model | 5 % of the data | 10 % | 25 % | 100 % |
|---|---|---|---|---|
| U-Net | 0.281 ± 0.004 | 0.324 ± 0.008 | 0.334 ± 0.003 | 0.345 ± 0.013 |
| U-Net + D4 augmentation | **0.318** ± 0.007 | **0.332** ± 0.012 | 0.342 ± 0.007 | **0.358** ± 0.009 |
| Equivariant U-Net (A) | 0.316 ± 0.009 | 0.331 ± 0.006 | **0.345** ± 0.007 | 0.346 ± 0.004 |
| U-Net + Huygens (B) | – | 0.294 ± 0.011 | 0.314 ± 0.007 | 0.334 ± 0.003 |
| A + B | – | 0.318 ± 0.010 | 0.304 ± 0.038 | 0.341 ± 0.008 |
| B + spontaneous ignition | – | 0.316 ± 0.004 | 0.331 ± 0.009 | 0.348 ± 0.006 |

"–": not trained at this fraction. Persistence (tomorrow's fire = today's fire) scores 0.107, and the fire frequency of each pixel 0.171.

![Test AUC-PR against the fraction of training data](docs/images/data_curves.png)

- **Symmetry helps most when data is scarce.** With 5 % of the data (749 patches), augmentation gains 0.037 over the U-Net and equivariance 0.035, for every seed. With all the data, no model clearly beats the U-Net.
- **Augmentation is enough.** It scores as well as the equivariant network on average, and overfits less.
- **B matches the U-Net up to 16 pixels from the fire**, the reach of its 16 propagation steps, but mostly through the learned extinction, not the propagation, and it predicts nothing beyond. Letting any pixel ignite on its own closes the gap.
- **The learned push direction does not follow the wind.** Neither do the data: only 50 % of the test samples spread downwind, no more than by chance ([details](docs/data.md#does-the-fire-of-ndws-spread-downwind)).

**Limitations.** Three seeds per setting, and no Huygens run at 5 %. Validation and test do not always agree: at 100 % of the data, augmentation scores 0.012 above the U-Net on test but 0.008 below on validation, and equivariance 0.001 above on test but 0.015 below on validation. The scores are not comparable with those of [1], measured on random 32 × 32 crops: we keep the full 64 × 64 patches, where fires are centred.

## Models

Every model has about 1.5 M parameters and takes 12 input maps (elevation, wind, weather, vegetation, population, today's fire).

**A. D4 symmetry.** The equivariant U-Net satisfies $f(g \cdot x) = g \cdot f(x)$ for the 8 elements $g$ of D4: turning the map turns the prediction. The wind is a vector, so its components rotate too. The group convolutions [2] are written from scratch (`src/models/equi_layers.py`).

![The 8 views of one fire under D4](docs/images/d4_views.png)

*The 8 views of one fire. Black: day t; red: new fire on day t+1; arrows: wind.*

**B. Huygens propagation.** The network predicts a spread rate $R$, a push direction $\mathbf{w}$ and an extinction $e$. A layer without parameters (`src/models/huygens.py`), our discrete version of Huygens' principle, which fire simulators such as FARSITE use [3], then spreads the fire $m_0$ of day t to the 8 neighbours $d$ of each pixel, for $K = 16$ steps:

```math
m_{k+1}(x) = 1 - \big(1 - m_k(x)\big) \prod_{d} \big(1 - m_k(x+d) p_d(x)\big), \qquad p_d(x) = 1 - \exp\big(-R(x) \exp\langle \mathbf{w}(x), -\hat d \rangle\big)
```

Extinction applies after the last step, then the optional spontaneous ignition $s$:

```math
P(\text{fire}) = 1 - \big(1 - m_{16}\ (1 - e)\big)(1 - s)
```

![Fields learned by the Huygens models on one test fire](docs/images/fields.png)

*One test fire. Black: day t; red: new fire on day t+1; black arrows: learned **w**; thin lines: elevation.*

## Installation

Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # unit tests
```

## Data

Download [Next Day Wildfire Spread](https://www.kaggle.com/fantineh/next-day-wildfire-spread) (TFRecords) into `data/raw/`, then:

```bash
python src/prepare_data.py --raw data/raw --out data/processed   # about 3.7 GB written
```

The splits hold 14,979 / 1,877 / 1,689 samples (train / validation / test). [docs/data.md](docs/data.md) describes the format, the orientation of the patches and the repaired defects.

## Training

`configs/base.yaml` holds every key with its default value; the other configs only override what changes.

```bash
python src/train.py --config configs/dummy.yaml --dry-run         # smoke test (2 batches, CPU)
python src/train.py --config configs/unet.yaml                    # one model
python src/train.py --ablation configs/ablation.yaml --skip-done  # 5 models x 10, 25, 100 % x 3 seeds
python src/train.py --ablation configs/ablation_huygens.yaml --skip-done   # spontaneous ignition
python src/train.py --ablation configs/ablation_low_data.yaml --only data.fraction=0.05 --skip-done
```

`--skip-done` skips the finished runs, so an interrupted sweep resumes with the same command. Each run writes `runs/<run_name>/` (config, history, best checkpoint) and one line of `results/metrics.csv`.

The 63 runs of the table took 16 hours on one NVIDIA T4 GPU. [docs/kaggle.md](docs/kaggle.md) explains how to run them on Kaggle, and [docs/training_choices.md](docs/training_choices.md) how we chose the loss, the number of steps, the propagation range and the weight decay.

## Evaluation and figures

```bash
python src/evaluate.py "runs/unet_bce-w3.0_*"               # test metrics
python src/evaluate.py runs/<run_name> --equivariance-test  # + D4 equivariance test
python src/visualize.py curves                              # score against the training fraction
python src/visualize.py fields runs/<run_name>              # predictions and learned fields
python scripts/poster_figures.py                            # figures of the poster (needs the run folders)
```

The best epoch and the F1 threshold are chosen on the validation split; nothing is tuned on the test split. For runs trained on another machine, add `--override data.dir=data/processed`.

The poster compiles with [Tectonic](https://tectonic-typesetting.github.io): `tectonic poster/poster.tex`.

## Repository layout

```
├── configs/    experiment configs (YAML)
├── data/       raw/, processed/, synthetic/ (not tracked)
├── docs/       data, training choices, Kaggle
├── notebooks/  data exploration
├── poster/     LaTeX source, figures and PDF
├── results/    metrics (CSV) and figures
├── scripts/    analyses, checks, figures, Kaggle notebooks
├── src/        data pipeline, models, training, evaluation
└── tests/      unit tests (pytest)
```

## References

1. F. Huot et al. *Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading From Remote-Sensing Data.* IEEE TGRS, 2022. [arXiv:2112.02447](https://arxiv.org/abs/2112.02447)
2. T. Cohen and M. Welling. *Group Equivariant Convolutional Networks.* ICML, 2016. [arXiv:1602.07576](https://arxiv.org/abs/1602.07576)
3. M. A. Finney. *FARSITE: Fire Area Simulator, Model Development and Evaluation.* USDA Forest Service, RMRS-RP-4, 1998. [Report](https://research.fs.usda.gov/treesearch/4617)
