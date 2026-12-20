"""Unit tests for masked wildfire evaluation metrics."""

import pytest
import torch

from src.metrics import compute_metrics, masked_auc_pr, masked_f1_iou


def test_perfect_predictions_ignore_minus_one() -> None:
    target = torch.tensor([[[1.0, 0.0], [-1.0, 1.0]]])
    # Logits: +10 for 1, -10 for 0, garbage (-999 or +999) on -1 pixel
    logits = torch.tensor([[[10.0, -10.0], [999.0, 10.0]]])
    m = compute_metrics(logits, target)

    assert abs(m["auc_pr"] - 1.0) < 1e-6
    assert abs(m["f1"] - 1.0) < 1e-6
    assert abs(m["iou"] - 1.0) < 1e-6
    assert m["ece"] < 1e-3


def test_changed_pixels_metrics() -> None:
    # Pixel (0,0): 1 -> 1 (persists)
    # Pixel (0,1): 0 -> 1 (ignites, changed!)
    # Pixel (1,0): 0 -> 0 (persists)
    # Pixel (1,1): 1 -> 0 (extinguishes, changed!)
    prev_fire = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    target = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    # Model predicts persistence (same as prev_fire): gets changed pixels completely wrong!
    logits = torch.tensor([[[10.0, -10.0], [-10.0, 10.0]]])

    m = compute_metrics(logits, target, prev_fire=prev_fire)
    assert m["changed_f1"] == 0.0
    assert m["changed_iou"] == 0.0


def test_empty_or_all_negative_target() -> None:
    target = torch.zeros(1, 1, 4, 4)
    probs = torch.rand(1, 1, 4, 4)
    assert masked_auc_pr(probs, target) == 0.0
    f1, iou = masked_f1_iou(probs, target)
    assert f1 == 0.0 and iou == 0.0


def test_best_threshold_maximizes_f1() -> None:
    from src.metrics import best_threshold

    probs = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.95])
    target = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0])  # last pixel invalid
    thr = best_threshold(probs, target)
    f1, _ = masked_f1_iou(probs, target, threshold=thr)
    # Brute force over every candidate threshold.
    best = max(masked_f1_iou(probs, target, threshold=float(t))[0] for t in probs[:-1])
    assert thr == pytest.approx(0.6)
    assert f1 == pytest.approx(best)


def test_best_threshold_keeps_ties_together() -> None:
    from src.metrics import best_threshold

    # Equal probabilities cannot be split by a threshold: the cut is 0.5 (both) or 0.9.
    probs = torch.tensor([0.9, 0.5, 0.5, 0.1])
    target = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert best_threshold(probs, target) in (pytest.approx(0.5), pytest.approx(0.9))
    assert best_threshold(torch.rand(5), torch.zeros(5)) == 0.5
