"""Equivariance tests for the D4 building blocks (src/models/equi_layers.py).

For every layer and every group element g we check ``layer(g . x) == g . layer(x)``, with the
actions of ``src/d4.py`` on each side:

* network input (12 channels, wind as a vector): ``d4.apply_d4``;
* hidden regular fields (B, C, 8, H, W): ``d4.act_regular``;
* invariant scalar fields (B, C, H, W): ``d4.transform_spatial``.

Exact checks run in float64 (tolerance 1e-10). Negative controls make sure the test does
detect a non-equivariant layer. Tests of the full models (step 7 of the plan) go here too.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn

from src import d4
from src.constants import N_CHANNELS
from src.models.equi_layers import (
    GroupBatchNorm,
    GroupConv,
    GroupMaxPool2d,
    GroupPool,
    GroupUpsample,
    LiftingConv,
    RegularToVector,
)
from src.models.equi_unet import EquiBackbone, EquiPhysicsEncoder, EquiUNet, PhysicsHead

G = list(range(d4.ORDER))
NON_IDENTITY = [g for g in G if g != d4.IDENTITY]
ATOL = 1e-10
B, SIZE = 2, 16

Action = Callable[[torch.Tensor, int], torch.Tensor]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _input(size: int = SIZE, channels: int = N_CHANNELS) -> torch.Tensor:
    return torch.randn(B, channels, size, size, dtype=torch.float64)


def _regular(channels: int = 5, size: int = SIZE) -> torch.Tensor:
    return torch.randn(B, channels, d4.ORDER, size, size, dtype=torch.float64)


def _error(layer: nn.Module, x: torch.Tensor, g: int, act_in: Action, act_out: Action) -> float:
    """Max absolute gap between ``layer(g . x)`` and ``g . layer(x)``."""
    return (layer(act_in(x, g)) - act_out(layer(x), g)).abs().max().item()


def _randomize_batchnorm(bn: nn.Module) -> nn.Module:
    """Non-trivial affine parameters and running statistics."""
    with torch.no_grad():
        bn.weight.uniform_(0.5, 2.0)
        bn.bias.uniform_(-1.0, 1.0)
        bn.running_mean.uniform_(-1.0, 1.0)
        bn.running_var.uniform_(0.5, 2.0)
    return bn


# --------------------------------------------------------------------------------------
# Layer by layer
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("kernel_size", [1, 3, 5])
@pytest.mark.parametrize("bias", [True, False])
def test_lifting_conv(g, kernel_size, bias):
    layer = LiftingConv(N_CHANNELS, 6, kernel_size, bias=bias).double()
    assert _error(layer, _input(), g, d4.apply_d4, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
def test_lifting_conv_other_wind_position(g):
    """The wind pair may sit anywhere in the input, as long as ``vector_idx`` says where."""
    vector_idx = (3, 0)
    layer = LiftingConv(5, 4, 3, vector_idx=vector_idx).double()

    def act_in(x, g):
        return d4.apply_d4(x, g, vector_idx)

    assert _error(layer, _input(channels=5), g, act_in, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
def test_lifting_conv_scalar_only(g):
    """With ``vector_idx=None`` every channel is a scalar: equivariant for scalar inputs."""
    layer = LiftingConv(N_CHANNELS, 4, 3, vector_idx=None).double()
    assert _error(layer, _input(), g, d4.transform_spatial, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("kernel_size", [1, 3, 5])
@pytest.mark.parametrize("bias", [True, False])
def test_group_conv(g, kernel_size, bias):
    layer = GroupConv(5, 7, kernel_size, bias=bias).double()
    assert _error(layer, _regular(), g, d4.act_regular, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("train", [True, False])
def test_group_batchnorm(g, train):
    layer = _randomize_batchnorm(GroupBatchNorm(5).double()).train(train)
    assert _error(layer, _regular(), g, d4.act_regular, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
def test_relu(g):
    assert _error(nn.ReLU(), _regular(), g, d4.act_regular, d4.act_regular) == 0.0


@pytest.mark.parametrize("g", G)
def test_group_max_pool(g):
    assert _error(GroupMaxPool2d(), _regular(), g, d4.act_regular, d4.act_regular) == 0.0


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_group_upsample(g, mode):
    layer = GroupUpsample(2, mode)
    assert _error(layer, _regular(size=8), g, d4.act_regular, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("mode", ["mean", "max"])
def test_group_pool_is_invariant(g, mode):
    """Group pooling outputs scalar fields: only the positions move."""
    layer = GroupPool(mode)
    assert _error(layer, _regular(), g, d4.act_regular, d4.transform_spatial) < ATOL


@pytest.mark.parametrize("g", G)
def test_regular_to_vector(g):
    """One regular field gives one vector field, which rotates with the map."""
    layer = RegularToVector()
    assert _error(layer, _regular(channels=1), g, d4.act_regular, d4.act_vector) < ATOL


# --------------------------------------------------------------------------------------
# Composition, including a U-Net style skip connection
# --------------------------------------------------------------------------------------


class _MiniUNet(nn.Module):
    """One encoder level, one decoder level and a skip connection, ending in GroupPool."""

    def __init__(self) -> None:
        super().__init__()
        self.lift = LiftingConv(N_CHANNELS, 4)
        self.enc = GroupConv(4, 4)
        self.bn = GroupBatchNorm(4)
        self.pool = GroupMaxPool2d()
        self.mid = GroupConv(4, 8)
        self.up = GroupUpsample(2, "bilinear")
        self.dec = GroupConv(8 + 4, 4)
        self.head = GroupPool()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = torch.relu(self.bn(self.enc(self.lift(x))))
        h = torch.relu(self.mid(self.pool(skip)))
        h = torch.cat([self.up(h), skip], dim=1)  # concatenate fields, keep the group axis
        return self.head(self.dec(h))


@pytest.mark.parametrize("g", G)
def test_chain_with_skip_connection(g):
    net = _MiniUNet().double()
    _randomize_batchnorm(net.bn)
    assert _error(net, _input(), g, d4.apply_d4, d4.transform_spatial) < ATOL


@pytest.mark.parametrize("g", G)
def test_float32_full_size(g):
    """Realistic setting: float32 and 64x64 patches, tolerance 1e-4 (SPEC §5.2)."""
    net = nn.Sequential(LiftingConv(N_CHANNELS, 8), nn.ReLU(), GroupConv(8, 8), GroupPool())
    x = torch.randn(B, N_CHANNELS, 64, 64)
    assert _error(net, x, g, d4.apply_d4, d4.transform_spatial) < 1e-4


# --------------------------------------------------------------------------------------
# Full models (step 7 of the plan)
# --------------------------------------------------------------------------------------


def _randomize_all_batchnorms(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if isinstance(m, GroupBatchNorm):
            _randomize_batchnorm(m)
    return model


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("train", [True, False])
def test_equi_backbone(g, train):
    """Small backbone (2 fields, depth 4, 16x16) in float64: regular in, regular out."""
    net = _randomize_all_batchnorms(EquiBackbone(base_channels=2, depth=4).double()).train(train)
    assert _error(net, _input(size=16), g, d4.apply_d4, d4.act_regular) < ATOL


@pytest.mark.parametrize("g", G)
def test_equi_unet(g):
    """Model A: the logit transforms like the target mask."""
    net = _randomize_all_batchnorms(EquiUNet(base_channels=2, depth=4).double()).eval()
    assert _error(net, _input(size=16), g, d4.apply_d4, d4.apply_d4_target) < ATOL


@pytest.mark.parametrize("g", [d4.element_index(1, 0), d4.element_index(0, 1)])
def test_equi_unet_default_config_float32(g):
    """Default configuration, real patch size, float32 (SPEC §5.2 tolerance).

    Only the two generators (90° rotation, reflection) are tested to keep the test fast:
    equivariance for the generators implies it for the whole group.
    """
    net = EquiUNet().eval()
    x = torch.randn(1, N_CHANNELS, 64, 64)
    assert _error(net, x, g, d4.apply_d4, d4.apply_d4_target) < 1e-4


def _physics_encoder(extinction: bool) -> EquiPhysicsEncoder:
    """Physics encoder with random head weights (they are zero at initialization)."""
    net = EquiPhysicsEncoder(base_channels=2, depth=4, extinction=extinction).double()
    with torch.no_grad():
        for p in net.head.parameters():
            p.normal_()
    return _randomize_all_batchnorms(net).eval()


@pytest.mark.parametrize("g", G)
def test_physics_fields(g):
    """R and e are scalar fields, w is a vector field (model A + B stays equivariant)."""
    net = _physics_encoder(extinction=True)
    x = _input(size=16)
    out, out_g = net(x), net(d4.apply_d4(x, g))
    for key in ("R", "e"):
        assert (out_g[key] - d4.transform_spatial(out[key], g)).abs().max() < ATOL
    assert (out_g["w"] - d4.act_vector(out["w"], g)).abs().max() < ATOL


def test_physics_head_ranges_and_init():
    head = PhysicsHead(4, extinction=True, r_init=0.1, e_init=0.2).double()
    fields = head(_regular(channels=4))
    assert set(fields) == {"R", "w", "e"}
    assert fields["R"].shape == (B, 1, SIZE, SIZE)
    assert fields["w"].shape == (B, 2, SIZE, SIZE)
    assert fields["e"].shape == (B, 1, SIZE, SIZE)
    # Zero-initialized weights: constant R and e at the requested values.
    assert torch.allclose(fields["R"], torch.full_like(fields["R"], 0.1))
    assert torch.allclose(fields["e"], torch.full_like(fields["e"], 0.2))
    # After random weights: R >= 0 and e in [0, 1].
    with torch.no_grad():
        for p in head.parameters():
            p.normal_()
    fields = head(_regular(channels=4))
    assert (fields["R"] >= 0).all()
    assert ((fields["e"] >= 0) & (fields["e"] <= 1)).all()
    assert "e" not in PhysicsHead(4, extinction=False)(_regular(channels=4).float())


def test_physics_encoder_gradients():
    """Gradients reach the R and w heads although R starts constant."""
    net = EquiPhysicsEncoder(base_channels=2, depth=2)
    fields = net(torch.randn(B, N_CHANNELS, 16, 16))
    (fields["R"].mean() + fields["w"].square().mean()).backward()
    assert net.head.r_conv.weight.grad.abs().sum() > 0
    assert net.head.w_conv.weight.grad.abs().sum() > 0


def test_equi_unet_shape_and_gradients():
    net = EquiUNet(base_channels=2, depth=4)
    out = net(torch.randn(B, N_CHANNELS, 64, 64))
    assert out.shape == (B, 1, 64, 64)
    out.mean().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_equi_unet_input_checks():
    with pytest.raises(ValueError):
        EquiUNet(base_channels=2, depth=4)(torch.randn(1, N_CHANNELS, 40, 40))  # 40 % 16 != 0
    with pytest.raises(ValueError):
        EquiUNet(base_channels=2, depth=2)(torch.randn(1, N_CHANNELS, 32, 16))  # not square


# --------------------------------------------------------------------------------------
# Negative controls: the test must catch non-equivariant layers
# --------------------------------------------------------------------------------------


def _max_error(layer, x, act_in, act_out) -> float:
    return max(_error(layer, x, g, act_in, act_out) for g in NON_IDENTITY)


def test_control_standard_conv_fails():
    """A standard convolution is not equivariant (only translation-equivariant)."""
    layer = nn.Conv2d(N_CHANNELS, 6, 3, padding=1).double()
    assert _max_error(layer, _input(), d4.apply_d4, d4.transform_spatial) > 1e-2


def test_control_wind_as_scalars_fails():
    """Treating (u, v) as two independent scalars breaks equivariance for real wind inputs."""
    layer = LiftingConv(N_CHANNELS, 6, 3, vector_idx=None).double()
    assert _max_error(layer, _input(), d4.apply_d4, d4.act_regular) > 1e-2


def test_control_per_subchannel_batchnorm_fails():
    """Separate statistics for each of the 8 sub-channels break equivariance."""
    bn = _randomize_batchnorm(nn.BatchNorm2d(5 * d4.ORDER).double()).eval()

    def layer(x):
        b, c, n, h, w = x.shape
        return bn(x.reshape(b, c * n, h, w)).reshape(b, c, n, h, w)

    assert _max_error(layer, _regular(), d4.act_regular, d4.act_regular) > 1e-2


# --------------------------------------------------------------------------------------
# Shapes, parameters, gradients and input checks
# --------------------------------------------------------------------------------------


def test_shapes():
    x = _input()
    f = LiftingConv(N_CHANNELS, 6).double()(x)
    assert f.shape == (B, 6, d4.ORDER, SIZE, SIZE)
    assert GroupConv(6, 3).double()(f).shape == (B, 3, d4.ORDER, SIZE, SIZE)
    assert GroupMaxPool2d()(f).shape == (B, 6, d4.ORDER, SIZE // 2, SIZE // 2)
    assert GroupUpsample()(f).shape == (B, 6, d4.ORDER, 2 * SIZE, 2 * SIZE)
    assert GroupPool()(f).shape == (B, 6, SIZE, SIZE)


def test_parameter_counts():
    """One learned filter per field pair: the 8 transformed copies are not parameters."""
    def n_params(m):
        return sum(p.numel() for p in m.parameters())

    assert n_params(LiftingConv(12, 16, 3)) == 16 * 12 * 9 + 16
    assert n_params(GroupConv(16, 32, 3)) == 32 * 16 * d4.ORDER * 9 + 32


def test_gradients_reach_weights():
    net = _MiniUNet().double()
    net(_input()).square().mean().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_invalid_inputs():
    with pytest.raises(ValueError):
        GroupConv(4, 4, kernel_size=2)
    with pytest.raises(ValueError):
        LiftingConv(N_CHANNELS, 4, kernel_size=4)
    with pytest.raises(ValueError):
        GroupMaxPool2d()(_regular(size=15))  # odd size: pooling grid not symmetric
    with pytest.raises(ValueError):
        GroupConv(4, 4)(_regular(channels=5))  # wrong number of fields
    with pytest.raises(ValueError):
        GroupConv(4, 4)(_input())  # not a regular field


# --------------------------------------------------------------------------------------
# Model A + B: equivariant encoder + Huygens propagation
# --------------------------------------------------------------------------------------


def _equi_huygens(steps: int = 4) -> nn.Module:
    """A + B with every optional field (e, s) and random head weights, float64, eval."""
    from src.models.huygens import HuygensModel

    encoder = EquiPhysicsEncoder(base_channels=2, depth=2, extinction=True, spot_ignition=True)
    with torch.no_grad():
        for p in encoder.head.parameters():
            p.normal_()
    _randomize_all_batchnorms(encoder)
    return HuygensModel(encoder, num_steps=steps).double().eval()


def _input_with_fire(size: int = SIZE) -> torch.Tensor:
    from src.constants import PREV_FIRE_IDX

    x = _input(size=size)
    x[:, PREV_FIRE_IDX] = (torch.rand(B, size, size, dtype=torch.float64) < 0.1).double()
    return x


@pytest.mark.parametrize("g", G)
def test_equi_huygens(g):
    """The full model A + B: the logit transforms like the target mask."""
    net = _equi_huygens()
    assert _error(net, _input_with_fire(), g, d4.apply_d4, d4.apply_d4_target) < 1e-8


def test_equi_huygens_physical_fields_are_equivariant():
    net, g = _equi_huygens(), d4.element_index(1, 1)
    x = _input_with_fire()
    f, f_g = net.physical_fields(x), net.physical_fields(d4.apply_d4(x, g))
    for key in ("R", "e", "s", "m0", "m"):
        assert (f_g[key] - d4.transform_spatial(f[key], g)).abs().max() < 1e-8, key
    assert (f_g["w"] - d4.act_vector(f["w"], g)).abs().max() < 1e-8


def test_equi_huygens_gradients_reach_every_head():
    from src.models.huygens import HuygensModel

    encoder = EquiPhysicsEncoder(base_channels=2, depth=2, extinction=True, spot_ignition=True)
    net = HuygensModel(encoder, num_steps=4)
    out = net(_input_with_fire().float())
    assert out.shape == (B, 1, SIZE, SIZE)
    out.mean().backward()
    for conv in ("r_conv", "w_conv", "e_conv", "s_conv"):
        grad = getattr(net.encoder.head, conv).weight.grad
        assert grad is not None and grad.abs().sum() > 0, conv
