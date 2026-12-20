"""Tests of the masked losses (INIT_REPO §5)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from src.losses import build_loss, masked_bce, masked_focal

LOSSES = [
    pytest.param(lambda z, y, v: masked_bce(z, y, v, pos_weight=3.0), id="bce"),
    pytest.param(lambda z, y, v: masked_focal(z, y, v), id="focal"),
    pytest.param(lambda z, y, v: masked_focal(z, y, v, normalize="pos"), id="focal-pos"),
]


def _batch(seed: int = 0, b: int = 2, h: int = 8, w: int = 8):
    g = torch.Generator().manual_seed(seed)
    logit = torch.randn(b, 1, h, w, generator=g) * 3
    y = (torch.rand(b, h, w, generator=g) < 0.2).float()
    valid = torch.rand(b, h, w, generator=g) < 0.7
    return logit, y, valid


@pytest.mark.parametrize("loss_fn", LOSSES)
def test_invalid_pixels_do_not_influence_loss(loss_fn) -> None:
    logit, y, valid = _batch()
    ref = loss_fn(logit, y, valid)

    garbage = logit.clone()
    garbage[:, 0][~valid] = torch.randn(int((~valid).sum())) * 1e3
    y2 = y.clone()
    y2[~valid] = 1.0 - y2[~valid]
    torch.testing.assert_close(loss_fn(garbage, y2, valid), ref)


@pytest.mark.parametrize("loss_fn", LOSSES)
def test_invalid_pixels_get_zero_gradient(loss_fn) -> None:
    logit, y, valid = _batch(seed=1)
    logit.requires_grad_(True)
    loss_fn(logit, y, valid).backward()
    grad = logit.grad[:, 0]
    assert torch.all(grad[~valid] == 0)
    assert torch.any(grad[valid] != 0)


def test_bce_matches_torch_on_valid_pixels() -> None:
    logit, y, valid = _batch(seed=2)
    expected = F.binary_cross_entropy_with_logits(logit[:, 0][valid], y[valid])
    torch.testing.assert_close(masked_bce(logit, y, valid, pos_weight=1.0), expected)


def test_bce_pos_weight_scales_fire_pixels_only() -> None:
    logit, _, valid = _batch(seed=3)
    ones = torch.ones_like(valid, dtype=torch.float)
    zeros = torch.zeros_like(valid, dtype=torch.float)
    # Only fire pixels: the loss is multiplied by w.
    torch.testing.assert_close(
        masked_bce(logit, ones, valid, pos_weight=5.0), 5.0 * masked_bce(logit, ones, valid)
    )
    # No fire pixel: pos_weight has no effect.
    torch.testing.assert_close(
        masked_bce(logit, zeros, valid, pos_weight=5.0), masked_bce(logit, zeros, valid)
    )


def test_focal_matches_formula() -> None:
    logit = torch.tensor([[[[2.0, -1.0, 0.5, -3.0]]]])
    y = torch.tensor([[[1.0, 1.0, 0.0, 0.0]]])
    valid = torch.ones_like(y, dtype=torch.bool)
    gamma, alpha = 2.0, 0.25

    p = torch.sigmoid(logit[:, 0])
    p_t = torch.where(y == 1, p, 1 - p)
    alpha_t = torch.where(y == 1, torch.tensor(alpha), torch.tensor(1 - alpha))
    expected = (-alpha_t * (1 - p_t) ** gamma * torch.log(p_t)).mean()
    torch.testing.assert_close(masked_focal(logit, y, valid, gamma, alpha), expected)


def test_focal_gamma_zero_is_weighted_bce() -> None:
    logit, y, valid = _batch(seed=4)
    # alpha = 0.5: half of the plain BCE.
    torch.testing.assert_close(
        masked_focal(logit, y, valid, gamma=0.0, alpha=0.5), 0.5 * masked_bce(logit, y, valid)
    )
    # alpha = w / (1 + w): BCE with pos_weight = w, divided by (1 + w).
    w = 3.0
    torch.testing.assert_close(
        masked_focal(logit, y, valid, gamma=0.0, alpha=w / (1 + w)),
        masked_bce(logit, y, valid, pos_weight=w) / (1 + w),
    )
    # alpha = None, gamma = 0: plain BCE.
    torch.testing.assert_close(
        masked_focal(logit, y, valid, gamma=0.0, alpha=None), masked_bce(logit, y, valid)
    )


def test_focal_downweights_easy_pixels() -> None:
    y = torch.ones(1, 1, 1)
    valid = torch.ones(1, 1, 1, dtype=torch.bool)
    ratios = []
    for z in (-2.0, 0.0, 2.0, 4.0):  # from hard to easy fire pixel
        logit = torch.full((1, 1, 1, 1), z)
        focal = masked_focal(logit, y, valid, gamma=2.0, alpha=None)
        ratios.append((focal / masked_bce(logit, y, valid)).item())
    # Ratio focal / BCE = (1 - p_t)^2: in (0, 1] and decreasing with the confidence.
    assert all(0 < r <= 1 for r in ratios)
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[-1] < 1e-3


def test_focal_normalize_pos() -> None:
    logit, y, valid = _batch(seed=5)
    n_valid, n_pos = valid.sum(), (valid & (y == 1)).sum()
    assert n_pos > 0
    torch.testing.assert_close(
        masked_focal(logit, y, valid, normalize="pos"),
        masked_focal(logit, y, valid, normalize="valid") * n_valid / n_pos,
    )


@pytest.mark.parametrize("loss_fn", LOSSES)
def test_large_logits_are_stable(loss_fn) -> None:
    logit = torch.tensor([[[[100.0, -100.0, 100.0, -100.0]]]], requires_grad=True)
    y = torch.tensor([[[1.0, 0.0, 0.0, 1.0]]])  # two confident right, two confident wrong
    valid = torch.ones_like(y, dtype=torch.bool)
    loss = loss_fn(logit, y, valid)
    loss.backward()
    assert math.isfinite(loss.item()) and loss.item() > 0
    assert torch.all(torch.isfinite(logit.grad))


@pytest.mark.parametrize("loss_fn", LOSSES)
def test_no_valid_pixel_gives_zero(loss_fn) -> None:
    logit, y, _ = _batch(seed=6)
    logit.requires_grad_(True)
    loss = loss_fn(logit, y, torch.zeros_like(y, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.all(logit.grad == 0)


@pytest.mark.parametrize("loss_fn", LOSSES)
def test_channel_axis_is_optional(loss_fn) -> None:
    logit, y, valid = _batch(seed=7)
    torch.testing.assert_close(loss_fn(logit, y, valid), loss_fn(logit[:, 0], y, valid))


def test_shape_mismatch_raises() -> None:
    logit, y, valid = _batch()
    with pytest.raises(ValueError):
        masked_bce(logit, y[:, :4], valid)
    with pytest.raises(ValueError):
        masked_focal(logit.repeat(1, 2, 1, 1), y, valid)


def test_build_loss() -> None:
    logit, y, valid = _batch(seed=8)
    bce = build_loss({"loss": {"name": "bce", "pos_weight": 3.0}})
    torch.testing.assert_close(bce(logit, y, valid), masked_bce(logit, y, valid, 3.0))
    focal = build_loss({"loss": {"name": "focal", "gamma": 1.0, "alpha": 0.5}})
    torch.testing.assert_close(focal(logit, y, valid), masked_focal(logit, y, valid, 1.0, 0.5))
    with pytest.raises(ValueError):
        build_loss({"loss": {"name": "dice"}})


def test_build_loss_ignores_other_loss_params() -> None:
    logit, y, valid = _batch(seed=9)
    section = {"pos_weight": 3.0, "gamma": 1.0, "alpha": 0.5, "normalize": "valid"}
    bce = build_loss({"loss": {"name": "bce", **section}})
    torch.testing.assert_close(bce(logit, y, valid), masked_bce(logit, y, valid, 3.0))
    focal = build_loss({"loss": {"name": "focal", **section}})
    torch.testing.assert_close(focal(logit, y, valid), masked_focal(logit, y, valid, 1.0, 0.5))
    with pytest.raises(ValueError, match="pos_wieght"):
        build_loss({"loss": {"name": "bce", "pos_wieght": 3.0}})
