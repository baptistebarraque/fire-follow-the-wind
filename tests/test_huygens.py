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



# --------------------------------------------------------------------------------------
# Log-space outputs, spontaneous ignition, HuygensModel
# --------------------------------------------------------------------------------------


def _source(size: int = 15) -> torch.Tensor:
    m0 = torch.zeros(1, 1, size, size)
    m0[0, 0, size // 2, size // 2] = 1.0
    return m0


def test_zero_rate_keeps_initial_fire() -> None:
    torch.manual_seed(3)
    prop = HuygensPropagation(num_steps=8)
    m0 = torch.rand(2, 1, 12, 12) * 0.9
    R = torch.zeros(2, 1, 12, 12)
    w = torch.randn(2, 2, 12, 12)
    assert torch.allclose(prop(m0, R, w), m0, atol=1e-6)


def test_logits_match_probabilities() -> None:
    torch.manual_seed(4)
    prop = HuygensPropagation(num_steps=5).double()
    m0 = (torch.rand(2, 1, 12, 12, dtype=torch.float64) < 0.2).double()
    R = torch.rand(2, 1, 12, 12, dtype=torch.float64) * 0.5
    w = torch.randn(2, 2, 12, 12, dtype=torch.float64)
    e = torch.rand(2, 1, 12, 12, dtype=torch.float64) * 0.5
    s = torch.rand(2, 1, 12, 12, dtype=torch.float64) * 0.01
    m = prop(m0, R, w, e=e, s=s)
    logit = prop(m0, R, w, e=e, s=s, return_logits=True)
    mid = (m > 1e-6) & (m < 1 - 1e-6)
    assert mid.sum() > 50
    assert torch.allclose(logit[mid], torch.logit(m[mid]), atol=1e-8)


def test_tiny_probabilities_keep_a_gradient() -> None:
    """float32, far from the source: m ~ 1e-10 used to round to 0 (zero gradient)."""
    prop = HuygensPropagation(num_steps=8)
    R = torch.full((1, 1, 15, 15), 0.01, requires_grad=True)
    w = torch.zeros(1, 2, 15, 15)
    m0 = _source()
    m = prop(m0, R, w)
    logit = prop(m0, R, w, return_logits=True)
    far = (0, 0, 7, 13)  # 6 pixels east of the source
    assert 0 < m[far].item() < 1e-8
    assert -30 < logit[far].item() < -15
    logit[far].backward()
    assert R.grad.abs().sum() > 0 and torch.isfinite(R.grad).all()


def test_out_of_reach_pixels_are_finite() -> None:
    prop = HuygensPropagation(num_steps=2)
    R = torch.full((1, 1, 15, 15), 0.3, requires_grad=True)
    w = torch.randn(1, 2, 15, 15, requires_grad=True)
    e = torch.full((1, 1, 15, 15), 0.2, requires_grad=True)
    logit = prop(_source(), R, w, e=e, return_logits=True)
    assert logit[0, 0, 0, 0].item() == -30.0  # 7 pixels away, 2 steps
    logit.sum().backward()
    for t in (R, w, e):
        assert torch.isfinite(t.grad).all()


def test_spontaneous_ignition() -> None:
    torch.manual_seed(5)
    prop = HuygensPropagation(num_steps=4)
    m0, R, w = _source(), torch.full((1, 1, 15, 15), 0.2), torch.randn(1, 2, 15, 15)
    e = torch.full((1, 1, 15, 15), 0.3)
    m = prop(m0, R, w, e=e)
    assert torch.allclose(prop(m0, R, w, e=e, s=torch.zeros_like(m0)), m, atol=1e-7)
    s = torch.full_like(m0, 0.05)
    m_s = prop(m0, R, w, e=e, s=s)
    assert torch.allclose(m_s, 1 - (1 - m) * (1 - s), atol=1e-6)
    assert m_s[0, 0, 0, 0] > 0.04  # out of reach of the front, lit by s alone


class _ConstantEncoder(torch.nn.Module):
    """R = 0, w = 0, e = 0: the model must return the initial fire."""

    def forward(self, x: torch.Tensor) -> dict:
        b, _, h, w = x.shape
        z = torch.zeros(b, 1, h, w)
        return {"R": z, "w": torch.zeros(b, 2, h, w), "e": z}


def test_model_reads_initial_fire_from_prev_fire_channel() -> None:
    from src.constants import N_CHANNELS, PREV_FIRE_IDX
    from src.models.huygens import HuygensModel

    x = torch.randn(2, N_CHANNELS, 16, 16)
    x[:, PREV_FIRE_IDX] = (torch.rand(2, 16, 16) < 0.2).float()
    model = HuygensModel(_ConstantEncoder(), num_steps=4)
    logit = model(x)
    assert logit.shape == (2, 1, 16, 16)
    assert torch.equal(logit[:, 0] > 0, x[:, PREV_FIRE_IDX] > 0.5)
    fields = model.physical_fields(x)
    assert set(fields) == {"R", "w", "e", "m0", "m"}
    assert torch.equal(fields["m0"], x[:, PREV_FIRE_IDX : PREV_FIRE_IDX + 1])


@pytest.mark.parametrize("name", ["unet_huygens", "equi_huygens"])
def test_build_huygens_models(name) -> None:
    from src.models import build_model

    model = build_model({"model": {"name": name, "base_channels": 2, "K": 3,
                                   "spot_ignition": True}})
    assert model.propagation.num_steps == 3
    fields = model.physical_fields(torch.randn(1, 12, 64, 64))
    assert {"R", "w", "e", "s"} <= set(fields)  # extinction on by default
    assert torch.allclose(fields["R"], torch.full_like(fields["R"], 0.1), atol=1e-6)


@pytest.mark.parametrize("name", ["unet_huygens", "equi_huygens"])
def test_build_huygens_models_use_e_init(name) -> None:
    """``model.e_init`` sets the initial extinction everywhere; a missing key keeps 0.1."""
    from src.models import build_model
    from src.train import build_config

    x = torch.randn(2, 12, 64, 64)
    cfg = {"model": {"name": name, "base_channels": 2, "e_init": 0.75}}
    e = build_model(cfg).physical_fields(x)["e"]
    assert torch.allclose(e, torch.full_like(e, 0.75), atol=1e-6)
    del cfg["model"]["e_init"]
    e = build_model(cfg).physical_fields(x)["e"]
    assert torch.allclose(e, torch.full_like(e, 0.1), atol=1e-6)
    # the configs of the ablation get 0.75 from base.yaml
    assert build_config(f"configs/{name}.yaml")["model"]["e_init"] == 0.75
