"""Unit tests for masked wildfire evaluation metrics."""

import pytest
import torch

from src.metrics import compute_metrics, masked_auc_pr, masked_brier, masked_f1_iou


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


# ---- AUC-PR with ties, Brier, calibration in the large, ignition AUC-PR ----------------


def test_auc_pr_matches_sklearn_with_ties() -> None:
    sk = pytest.importorskip("sklearn.metrics")
    gen = torch.Generator().manual_seed(0)
    y = (torch.rand(5000, generator=gen) < 0.05).float()
    # Few distinct values: many ties, whose order must not matter.
    p = torch.randint(0, 5, (5000,), generator=gen).float() / 4 * 0.6 + 0.3 * y
    expected = sk.average_precision_score(y.numpy(), p.numpy())
    assert masked_auc_pr(p, y) == pytest.approx(expected, abs=1e-6)
    # A constant prediction is worth the positive rate, whatever the order.
    assert masked_auc_pr(torch.full_like(y, 0.3), y) == pytest.approx(float(y.mean()), abs=1e-6)


def test_auc_pr_is_invariant_to_the_order_of_tied_pixels() -> None:
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    p = torch.tensor([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    perm = torch.tensor([3, 0, 5, 2, 1, 4])
    assert masked_auc_pr(p, y) == pytest.approx(masked_auc_pr(p[perm], y[perm]))


def test_brier_and_calibration_in_the_large() -> None:
    target = torch.tensor([[1.0, 0.0, 0.0, -1.0]])
    probs = torch.tensor([[1.0, 0.0, 0.0, 0.7]])
    assert masked_brier(probs, target) == pytest.approx(0.0)
    assert masked_brier(torch.full_like(probs, 0.5), target) == pytest.approx(0.25)

    logits = torch.logit(torch.tensor([[0.8, 0.2, 0.2, 0.99]]))
    m = compute_metrics(logits, target)
    assert m["fire_rate"] == pytest.approx(1 / 3)
    assert m["mean_prob"] == pytest.approx(0.4, abs=1e-6)  # the invalid pixel is ignored
    assert m["brier"] == pytest.approx(0.04, abs=1e-6)


def test_ignition_auc_pr_keeps_only_pixels_not_burning_on_day_j() -> None:
    # Row 0: burning on day J (persists, goes out); rows 1-2: not burning on day J.
    prev = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    # Ignition ranked first among the pixels off on day J; the extinction pixel scores high.
    logits = torch.tensor([[0.0, 9.0], [5.0, -1.0], [-2.0, -3.0]])
    m = compute_metrics(logits, target, prev_fire=prev)
    assert m["ignition_auc_pr"] == pytest.approx(1.0)
    assert m["auc_pr"] < 1.0

    # Persistence: every pixel off on day J gets the same score -> the ignition rate.
    persistence = torch.where(prev > 0.5, 10.0, -10.0)
    m = compute_metrics(persistence, target, prev_fire=prev)
    assert m["ignition_auc_pr"] == pytest.approx(0.25)

    # A pixel whose day-J fire is unknown is left out.
    prev_valid = torch.tensor([[True, True], [False, True], [True, True]])
    m = compute_metrics(logits, target, prev_fire=prev, prev_valid=prev_valid)
    assert m["ignition_auc_pr"] == 0.0  # the only ignition is unknown: no positive left
