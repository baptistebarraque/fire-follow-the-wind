"""Unit tests for masked wildfire evaluation metrics."""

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
