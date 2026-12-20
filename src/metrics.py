"""Masked evaluation metrics for wildfire spread prediction.

All metrics exclude invalid pixels (where mask == False or target == -1).
Also computes metrics restricted to pixels that change state between day J
(prev_fire) and day J+1 (target) to avoid rewarding trivial persistence.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def _valid_mask(
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return boolean mask of valid pixels (excludes target == -1)."""
    valid = target >= 0
    if mask is not None:
        valid = valid & mask.bool()
    return valid


def masked_auc_pr(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute exact Area Under Precision-Recall Curve on valid pixels.

    Step-wise average precision, as ``sklearn.metrics.average_precision_score``: precision
    and recall are taken at each distinct probability, so tied pixels count as one block
    (the result does not depend on how the sort orders them)."""
    valid = _valid_mask(target, mask)
    p = probs[valid].detach().float().reshape(-1)
    y = (target[valid] > 0.5).detach().long().reshape(-1)

    n_pos = int(y.sum().item())
    if n_pos == 0 or p.numel() == 0:
        return 0.0

    # Sort predictions descending
    p_sorted, order = torch.sort(p, descending=True)
    y_sorted = y[order].float()

    tp = torch.cumsum(y_sorted, dim=0)
    ranks = torch.arange(1, y_sorted.numel() + 1, device=p.device, dtype=torch.float32)
    precision = tp / ranks
    recall = tp / float(n_pos)

    # One operating point per distinct probability: the end of each block of ties.
    end_of_group = torch.ones_like(p_sorted, dtype=torch.bool)
    end_of_group[:-1] = p_sorted[:-1] > p_sorted[1:]
    precision, recall = precision[end_of_group], recall[end_of_group]

    # Standard step-wise average precision: sum_k P_k * (R_k - R_{k-1})
    recall_prev = torch.cat([torch.zeros(1, device=p.device), recall[:-1]])
    ap = torch.sum((recall - recall_prev) * precision)
    return float(ap.item())


def masked_f1_iou(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Compute masked F1 and IoU for the positive (fire) class."""
    valid = _valid_mask(target, mask)
    if not valid.any():
        return 0.0, 0.0

    pred = (probs[valid] >= threshold)
    y = (target[valid] > 0.5)

    tp = float((pred & y).sum().item())
    fp = float((pred & ~y).sum().item())
    fn = float((~pred & y).sum().item())

    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return f1, iou


def best_threshold(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Probability threshold maximizing F1 on valid pixels (to be tuned on validation).

    Exact: every distinct probability is a candidate. A pixel is predicted on fire when
    ``probs >= threshold``, as in ``masked_f1_iou``. Returns 0.5 when there is no valid
    fire pixel.
    """
    valid = _valid_mask(target, mask)
    p = probs[valid].detach().float().reshape(-1)
    y = (target[valid] > 0.5).detach().float().reshape(-1)
    n_pos = float(y.sum().item())
    if n_pos == 0 or p.numel() == 0:
        return 0.5

    p_sorted, order = torch.sort(p, descending=True)
    tp = torch.cumsum(y[order], dim=0)
    n_pred = torch.arange(1, p.numel() + 1, device=p.device, dtype=torch.float32)
    f1 = 2.0 * tp / (n_pred + n_pos)
    # Only cut at the end of a group of equal probabilities: ">= threshold" keeps all ties.
    end_of_group = torch.ones_like(p_sorted, dtype=torch.bool)
    end_of_group[:-1] = p_sorted[:-1] > p_sorted[1:]
    f1 = torch.where(end_of_group, f1, torch.full_like(f1, -1.0))
    return float(p_sorted[torch.argmax(f1)].item())


def masked_brier(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Brier score on valid pixels: mean of (p - y)^2. A proper scoring rule: it rewards
    both ranking and calibration, without the binning of the ECE."""
    valid = _valid_mask(target, mask)
    p = probs[valid].detach().double().reshape(-1)
    y = (target[valid] > 0.5).detach().double().reshape(-1)
    if p.numel() == 0:
        return 0.0
    return float(((p - y) ** 2).mean().item())


def masked_ece(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) on valid pixels."""
    valid = _valid_mask(target, mask)
    p = probs[valid].detach().float().reshape(-1)
    y = (target[valid] > 0.5).detach().float().reshape(-1)
    if p.numel() == 0:
        return 0.0

    ece = 0.0
    n_total = float(p.numel())
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1, device=p.device)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        count = int(in_bin.sum().item())
        if count > 0:
            acc = float(y[in_bin].mean().item())
            conf = float(p[in_bin].mean().item())
            ece += (count / n_total) * abs(acc - conf)
    return ece


def compute_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    prev_fire: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
    prev_valid: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute all masked metrics (and changing-pixel metrics if prev_fire is given).

    Args:
        logits: Model output logits of shape (B, 1, H, W) or (B, H, W).
        target: Ground-truth fire mask (with -1 for invalid pixels).
        mask: Optional boolean mask of valid pixels.
        prev_fire: Optional day-J fire mask; if provided, also computes metrics
            restricted to pixels where (prev_fire > 0.5) != (target > 0.5) (``changed_*``:
            ignitions against extinctions), and the AUC-PR restricted to the pixels not
            burning on day J (``ignition_auc_pr``: where does the fire go? Persistence
            gets the ignition rate, the floor).
        threshold: Probability threshold for F1 and IoU.
        prev_valid: Optional boolean mask, False where the day-J fire is unknown: such
            pixels are left out of the changing-pixel and ignition metrics.

    Also returns ``brier`` and the calibration in the large: ``mean_prob`` (mean predicted
    probability) against ``fire_rate`` (fraction of valid pixels on fire).
    """
    probs = torch.sigmoid(logits)
    auc_pr = masked_auc_pr(probs, target, mask)
    f1, iou = masked_f1_iou(probs, target, mask, threshold=threshold)
    ece = masked_ece(probs, target, mask)
    valid = _valid_mask(target, mask)

    results: Dict[str, float] = {
        "auc_pr": auc_pr,
        "f1": f1,
        "iou": iou,
        "ece": ece,
        "brier": masked_brier(probs, target, mask),
        "mean_prob": float(probs[valid].double().mean().item()) if valid.any() else 0.0,
        "fire_rate": float((target[valid] > 0.5).double().mean().item()) if valid.any() else 0.0,
    }

    if prev_fire is not None:
        known = valid if prev_valid is None else valid & prev_valid.bool()
        changed = known & ((prev_fire > 0.5) != (target > 0.5))
        results["ignition_auc_pr"] = masked_auc_pr(probs, target, known & (prev_fire <= 0.5))
        results["changed_auc_pr"] = masked_auc_pr(probs, target, changed)
        c_f1, c_iou = masked_f1_iou(probs, target, changed, threshold=threshold)
        results["changed_f1"] = c_f1
        results["changed_iou"] = c_iou

    return results
