"""Unit tests for the differentiable Huygens propagation module."""

import pytest
import torch

from src.models.huygens import HuygensPropagation


def _d4_transform_scalar(x: torch.Tensor, k_rot: int, flip: bool) -> torch.Tensor:
    """Apply D4 transformation (rot90 k_rot times CCW, then optional horizontal flip)."""
    out = torch.rot90(x, k=k_rot, dims=(-2, -1))
    if flip:
        out = torch.flip(out, dims=(-1,))
    return out


def _d4_transform_vector(w: torch.Tensor, k_rot: int, flip: bool) -> torch.Tensor:
    """Apply D4 transformation to a 2D vector field w=(u, v) in (east, north)."""
    # First spatially permute the field
    w_t = _d4_transform_scalar(w, k_rot, flip)
    u = w_t[:, 0:1]
    v = w_t[:, 1:2]
    # Rotate vector components by k_rot * 90 deg CCW: (u, v) -> (-v, u)
    for _ in range(k_rot % 4):
        u, v = -v, u
    # Horizontal flip negates east component u
    if flip:
        u = -u
    return torch.cat([u, v], dim=1)


def test_shapes_and_range() -> None:
    torch.manual_seed(0)
    prop = HuygensPropagation(num_steps=8)
    m0 = torch.zeros(2, 1, 16, 16)
    m0[:, :, 8, 8] = 1.0
    R = torch.rand(2, 1, 16, 16) * 0.5
    w = torch.randn(2, 2, 16, 16) * 0.5
    e = torch.rand(2, 1, 16, 16) * 0.2

    m_k = prop(m0, R, w, e=e)
    assert m_k.shape == (2, 1, 16, 16)
    assert torch.all(m_k >= 0.0) and torch.all(m_k <= 1.0)

    logits = prop(m0, R, w, e=e, return_logits=True)
    assert logits.shape == (2, 1, 16, 16)
    assert torch.isfinite(logits).all()


def test_monotonicity() -> None:
    torch.manual_seed(1)
    prop = HuygensPropagation(num_steps=6)
    m0 = torch.zeros(1, 1, 17, 17)
    m0[0, 0, 8, 8] = 1.0
    R_low = torch.full((1, 1, 17, 17), 0.1)
    R_high = torch.full((1, 1, 17, 17), 0.5)
    w = torch.zeros(1, 2, 17, 17)

    m_low = prop(m0, R_low, w)
    m_high = prop(m0, R_high, w)

    # Without extinction, m_K >= m0 everywhere
    assert torch.all(m_low >= m0 - 1e-6)
    # Higher spread rate R yields >= fire probability everywhere
    assert torch.all(m_high >= m_low - 1e-6)
    assert m_high.sum() > m_low.sum()


def test_wind_anisotropy_direction() -> None:
    prop = HuygensPropagation(num_steps=4, dt=1.0, kappa=1.5)
    m0 = torch.zeros(1, 1, 15, 15)
    m0[0, 0, 7, 7] = 1.0
    R = torch.full((1, 1, 15, 15), 0.2)
    # Strong wind blowing East: (u=+1, v=0)
    w = torch.zeros(1, 2, 15, 15)
    w[0, 0] = 1.0

    m_k = prop(m0, R, w)
    east_prob = m_k[0, 0, 7, 10]
    west_prob = m_k[0, 0, 7, 4]
    assert east_prob > west_prob


@pytest.mark.parametrize("k_rot", [0, 1, 2, 3])
@pytest.mark.parametrize("flip", [False, True])
def test_d4_equivariance(k_rot: int, flip: bool) -> None:
    torch.manual_seed(42)
    prop = HuygensPropagation(num_steps=6)
    m0 = torch.rand(2, 1, 16, 16) * 0.5
    R = torch.rand(2, 1, 16, 16) * 0.4
    w = torch.randn(2, 2, 16, 16) * 0.5
    e = torch.rand(2, 1, 16, 16) * 0.3

    m_k = prop(m0, R, w, e=e)
    m_k_expected = _d4_transform_scalar(m_k, k_rot, flip)

    m0_t = _d4_transform_scalar(m0, k_rot, flip)
    R_t = _d4_transform_scalar(R, k_rot, flip)
    w_t = _d4_transform_vector(w, k_rot, flip)
    e_t = _d4_transform_scalar(e, k_rot, flip)

    m_k_actual = prop(m0_t, R_t, w_t, e=e_t)
    assert torch.allclose(m_k_actual, m_k_expected, atol=1e-5, rtol=1e-5)


def test_gradients_nonzero_and_finite() -> None:
    torch.manual_seed(7)
    prop = HuygensPropagation(num_steps=5)
    m0 = torch.zeros(1, 1, 13, 13)
    m0[0, 0, 6, 6] = 1.0
    R = torch.full((1, 1, 13, 13), 0.25, requires_grad=True)
    w = torch.randn(1, 2, 13, 13, requires_grad=True)
    e = torch.full((1, 1, 13, 13), 0.1, requires_grad=True)

    m_k = prop(m0, R, w, e=e)
    loss = m_k.sum()
    loss.backward()

    for name, tensor in [("R", R), ("w", w), ("e", e)]:
        assert tensor.grad is not None, f"{name}.grad is None"
        assert torch.isfinite(tensor.grad).all(), f"{name}.grad has non-finite values"
        assert tensor.grad.abs().sum() > 0, f"{name}.grad is all zeros"


def test_extinction_bounds() -> None:
    prop = HuygensPropagation(num_steps=4)
    m0 = torch.zeros(1, 1, 9, 9)
    m0[0, 0, 4, 4] = 1.0
    R = torch.full((1, 1, 9, 9), 0.3)
    w = torch.zeros(1, 2, 9, 9)

    m_no_ext = prop(m0, R, w, e=None)
    m_zero_ext = prop(m0, R, w, e=torch.zeros_like(m0))
    m_full_ext = prop(m0, R, w, e=torch.ones_like(m0))

    assert torch.allclose(m_no_ext, m_zero_ext, atol=1e-6)
    assert torch.allclose(m_full_ext, torch.zeros_like(m0), atol=1e-6)

