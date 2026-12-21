"""Masked training losses for next-day fire prediction (INIT_REPO §2.5, SPEC §5.4).

Both losses take raw logits and are averaged over valid pixels only (``valid == False``
where ``FireMask == -1``): an invalid pixel contributes neither to the loss nor to the
gradient, whatever the logit there.

Shapes: ``logit`` is ``(B, 1, H, W)`` (or ``(B, H, W)``), ``y`` and ``valid`` are
``(B, H, W)``; ``y`` is in {0, 1}.

Notation: ``p = sigmoid(logit)``.

* ``masked_bce``: ``l = -[w * y * log(p) + (1 - y) * log(1 - p)]``. Fire pixels (rare)
  weigh ``w = pos_weight`` times more. Fixed per-class weighting; biases the optimal ``p``
  upwards, so the decision threshold must be tuned on validation.
* ``masked_focal`` (Lin et al., 2017): ``l = -alpha_t * (1 - p_t)**gamma * log(p_t)``,
  with ``p_t`` the probability given to the true class and ``alpha_t = alpha`` for fire
  pixels, ``1 - alpha`` otherwise. The factor ``(1 - p_t)**gamma`` downweights easy pixels
  (far from the fire, or persistent fire) and focuses on hard ones (the front). With
  ``gamma = 0`` it reduces to a class-weighted BCE: ``alpha = w / (1 + w)`` gives
  ``masked_bce(pos_weight=w) / (1 + w)``.

The two losses do not have the same scale: compare runs with the metrics (AUC-PR, F1, IoU),
never with the loss values.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F

LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _prepare(
    logit: torch.Tensor, y: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop the channel axis of ``logit`` and check that the three shapes agree."""
    if logit.dim() == y.dim() + 1:
        if logit.shape[1] != 1:
            raise ValueError(f"logit must have a single channel, got shape {tuple(logit.shape)}")
        logit = logit[:, 0]
    if logit.shape != y.shape or y.shape != valid.shape:
        raise ValueError(
            f"shape mismatch: logit {tuple(logit.shape)}, y {tuple(y.shape)}, "
            f"valid {tuple(valid.shape)}"
        )
    return logit, y.to(logit.dtype), valid.to(logit.dtype)


def _masked_mean(loss: torch.Tensor, valid: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """Sum of ``loss`` over valid pixels divided by ``denom`` (at least 1).

    ``torch.where`` (not a product) so that a non-finite value on an invalid pixel cannot
    leak into the result. Returns a zero still attached to the graph when nothing is valid.
    """
    total = torch.where(valid > 0, loss, torch.zeros_like(loss)).sum()
    return total / denom.clamp_min(1.0)


def masked_bce(
    logit: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, pos_weight: float = 1.0
) -> torch.Tensor:
    """BCE on logits, fire pixels weighted by ``pos_weight``, mean over valid pixels."""
    logit, y, valid = _prepare(logit, y, valid)
    w = torch.as_tensor(pos_weight, dtype=logit.dtype, device=logit.device)
    loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=w, reduction="none")
    return _masked_mean(loss, valid, valid.sum())


def masked_focal(
    logit: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
    gamma: float = 2.0,
    alpha: float | None = 0.25,
    normalize: str = "valid",
) -> torch.Tensor:
    """Binary focal loss on logits, over valid pixels.

    ``alpha`` weighs fire pixels (``1 - alpha`` for the others); ``None`` disables class
    weighting. The default 0.25 is the one of Lin et al. for object detection, where it
    *lowers* the weight of positives because ``gamma`` already removes the easy negatives;
    it is worth tuning (0.25 / 0.5 / 0.75) on NDWS.

    ``normalize``: ``"valid"`` divides by the number of valid pixels (as ``masked_bce``);
    ``"pos"`` divides by the number of valid fire pixels, as in the paper. With
    ``"valid"`` the loss is small (most pixels are easy), which acts like a lower learning
    rate.
    """
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if alpha is not None and not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if normalize not in ("valid", "pos"):
        raise ValueError(f"normalize must be 'valid' or 'pos', got {normalize!r}")

    logit, y, valid = _prepare(logit, y, valid)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")  # -log(p_t)
    # 1 - p_t = sigmoid(-z) if y = 1, sigmoid(z) if y = 0: computed directly from the logit,
    # more accurate than 1 - exp(-ce) when p_t is close to 1.
    one_minus_pt = torch.sigmoid((1.0 - 2.0 * y) * logit)
    loss = one_minus_pt.pow(gamma) * ce
    if alpha is not None:
        loss = (alpha * y + (1.0 - alpha) * (1.0 - y)) * loss

    denom = valid.sum() if normalize == "valid" else (valid * y).sum()
    return _masked_mean(loss, valid, denom)


# Parameters of each loss in the ``loss`` config section.
LOSS_PARAMS = {
    "bce": ("pos_weight",),
    "focal": ("gamma", "alpha", "normalize"),
}


def loss_params(loss_cfg: dict) -> dict:
    """Parameters of the selected loss (``loss_cfg["name"]``) found in ``loss_cfg``.

    The section may hold the parameters of every loss (as ``configs/base.yaml`` does), so
    that ``--override loss.name=focal`` is enough to switch: the parameters of the other
    losses are ignored. An unknown key raises ``ValueError`` (typo guard)."""
    name = loss_cfg["name"]
    if name not in LOSS_PARAMS:
        raise ValueError(f"unknown loss name {name!r}")
    known = {"name"}.union(*LOSS_PARAMS.values())
    unknown = set(loss_cfg) - known
    if unknown:
        raise ValueError(f"unknown loss parameters {sorted(unknown)}")
    return {k: loss_cfg[k] for k in LOSS_PARAMS[name] if k in loss_cfg}


def build_loss(cfg: dict) -> LossFn:
    """Loss from the ``loss`` section of a config, e.g. ``{name: bce, pos_weight: 3.0}`` or
    ``{name: focal, gamma: 2.0, alpha: 0.25}``. Returns ``fn(logit, y, valid) -> Tensor``."""
    params = loss_params(cfg["loss"])
    fn = masked_bce if cfg["loss"]["name"] == "bce" else masked_focal
    return partial(fn, **params)
