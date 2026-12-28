# Training choices

Every choice below was made on the validation split, never on the test split. The loss, the budget and the optimizer are the same for all models.

## Loss

Masked BCE with `pos_weight = 3`, chosen on the reference U-Net with 25 % of the training data, 30 epochs and 3 seeds (`configs/loss_comparison.yaml`). Six losses were compared: BCE with `pos_weight` 1, 3 and 10, and the focal loss with γ = 2 and α = 0.25, 0.5 and 0.75. Results: `results/loss_comparison.csv`; figures: `python scripts/plot_loss_comparison.py`.

- **Ranking of the pixels: no significant difference.** The AUC-PR goes from 0.283 to 0.294, within seed noise (paired t-test: p ≥ 0.06). BCE with `pos_weight = 3` has the best mean (0.294) and by far the smallest standard deviation over seeds (0.002, against 0.006 to 0.010).
- **`pos_weight` shifts the scale of the probabilities, not the ranking.** The best F1 threshold follows the theoretical shift of log(w) on the logit, and the F1 stays the same (0.361 to 0.362).
- **Calibration decides.** The focal losses overestimate the fire by a factor of 6 to 9 (ECE 0.07 to 0.11), BCE with `pos_weight = 10` by a factor of 4. BCE with `pos_weight = 3` stays well calibrated (Brier score 0.0125, ECE 0.010) and converges faster than `pos_weight = 1`.
- If calibrated probabilities matter most, `pos_weight = 1` is the best calibrated (ECE 0.003), for the same AUC-PR up to noise.

## Budget and optimization

Set in `configs/base.yaml`, from the loss comparison runs,
whose best epoch fell between 22 and 30 out of 30 at 25 % of the data:

- `train.min_steps = 1740`: the number of epochs (`train.epochs = 30`) is raised so that
  every run makes at least 1740 optimizer steps, i.e. 30 epochs at 25 % and 100 %, but 76
  at 10 % (23 batches per epoch instead of 58) and 159 at 5 %. Without it the 10 % runs would be compared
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

## Propagation range K

`configs/ablation_k.yaml` varies the propagation range of `unet_huygens` at 100 % of the
data: K = 8, 16, 32 steps × 3 seeds. With K steps, the fire reaches pixels at most K away
(8-neighborhood): 73 % of the validation fire pixels of day J+1 lie within 8 pixels of the
day-J fire, 89 % within 16, about 98 % within 32. The question is whether the recall gained
at K = 32 beats the false positives of a wider spread (compare the AUC-PR). The K = 16 runs
are those of the main ablation: run in the same state, `--skip-done` does not repeat them.
Result (validation AUC-PR, 3 seeds): 0.259 ± 0.002 at K = 8, 0.285 ± 0.003 at K = 16,
0.270 ± 0.010 at K = 32; K = 16 stays. Figures: `python scripts/plot_ablation_k.py`.

## Weight decay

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

## Reading the metrics

- `auc_pr` is computed on every valid pixel, `auc_pr_ignition` on the pixels that do not burn on day J ("new fire").
- `auc_pr_changed` keeps only the pixels whose state changes. There, burning on day J means exactly being out on day J+1, so a model that rightly relies on the day-J fire is pushed below chance. The chance level is 0.603 on validation. `auc_pr_ignition` is the cleaner measure of what a model adds to the persistence.
