# Fire Follows the Wind

**Wind-Equivariant Networks with Differentiable Huygens Propagation for Wildfire Spread Prediction**

Deep Learning course project (3A MDS, CentraleSupélec, 2026-2027).

The goal is to predict the next-day fire mask from the current fire, terrain, vegetation and weather. We build two pieces of physical knowledge into the architecture:

- equivariance to the dihedral group D4 (90° rotations and reflections), with wind treated as a vector field;
- a differentiable fire-spread module based on Huygens' principle.

## Data

*Next Day Wildfire Spread* dataset (Huot et al., 2022), available on [Kaggle](https://www.kaggle.com/fantineh/next-day-wildfire-spread) as TFRecords. Put the files in `data/raw/`; they are not tracked by git.

## Installation

Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Note on `escnn`**: its dependency `lie_learn` ships no prebuilt wheel and often fails to install from PyPI. If `pip install escnn` fails, install `lie_learn` from GitHub first:

```bash
pip install git+https://github.com/AMLab-Amsterdam/lie_learn
pip install escnn
```

On Windows this build requires the Visual Studio C++ Build Tools. The easiest option is to run the equivariant models on Linux (Colab, Kaggle or a cluster).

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

## Tests

```bash
pytest
```
