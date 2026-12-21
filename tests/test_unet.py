"""Tests for the baseline U-Net and its parity with the equivariant U-Net."""

import pytest
import torch
import torch.nn as nn

from src import d4
from src.constants import N_CHANNELS
from src.models import build_model
from src.models.equi_layers import GroupBatchNorm, GroupConv, GroupMaxPool2d, LiftingConv
from src.models.equi_unet import EquiUNet
from src.models.unet import UNet


def _n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_shape_and_gradients():
    net = UNet()
    out = net(torch.randn(2, N_CHANNELS, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    out.mean().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("cls", [UNet, EquiUNet])
def test_logit_bias_init(cls):
    """With the head weights at zero, the logit is the initial bias everywhere."""
    net = cls(base_channels=2, depth=2, bias_init=-3.4).eval()
    head = net.head if cls is UNet else net.head.conv
    nn.init.zeros_(head.weight)
    out = net(torch.randn(2, N_CHANNELS, 16, 16))
    assert torch.allclose(out, torch.full_like(out, -3.4))


@pytest.mark.parametrize("name", ["unet", "equi"])
def test_build_model_uses_logit_bias_init(name):
    cfg = {"model": {"name": name, "base_channels": 2, "depth": 2, "logit_bias_init": -3.4}}
    net = build_model(cfg)
    head = net.head if name == "unet" else net.head.conv
    assert torch.allclose(head.bias, torch.tensor(-3.4))
    del cfg["model"]["logit_bias_init"]  # missing key: bias at 0, as before
    head = build_model(cfg).head
    assert torch.equal((head if name == "unet" else head.conv).bias, torch.zeros(1))


def test_parameter_count_matches_spec():
    """SPEC §4.0: about 1-2 M parameters, for the baseline and for the equivariant U-Net."""
    assert 1_000_000 <= _n_params(UNet()) <= 2_000_000
    assert 1_000_000 <= _n_params(EquiUNet()) <= 2_000_000


# Each layer type of the U-Net and its equivariant counterpart.
_COUNTERPART = {
    nn.Conv2d: (LiftingConv, GroupConv),
    nn.BatchNorm2d: (GroupBatchNorm,),
    nn.ReLU: (nn.ReLU,),
}


def test_same_structure_as_equivariant_unet():
    """The two backbones are identical up to equivariance: same blocks, same layers in order."""
    unet, equi = UNet().backbone, EquiUNet().backbone
    blocks_u = [unet.inc, *unet.down, *unet.up]
    blocks_e = [equi.inc, *equi.down, *equi.up]
    assert len(blocks_u) == len(blocks_e)
    for block_u, block_e in zip(blocks_u, blocks_e, strict=True):
        assert len(block_u) == len(block_e)
        for layer_u, layer_e in zip(block_u, block_e, strict=True):
            assert isinstance(layer_e, _COUNTERPART[type(layer_u)]), (layer_u, layer_e)
    assert isinstance(unet.pool, nn.MaxPool2d) and isinstance(equi.pool, GroupMaxPool2d)
    assert unet.upsample.mode == equi.upsample.mode


def test_comparable_parameter_count():
    """Default sizes (14 channels vs 5 fields) give a comparable number of parameters."""
    ratio = _n_params(EquiUNet()) / _n_params(UNet())
    assert 0.8 <= ratio <= 1.5, ratio


def test_unet_is_not_equivariant():
    """Control: a plain U-Net does not satisfy the D4 constraint."""
    net = UNet(base_channels=4).eval()
    x = torch.randn(1, N_CHANNELS, 32, 32)
    y = net(x)
    errors = [(net(d4.apply_d4(x, g)) - d4.apply_d4_target(y, g)).abs().max().item()
              for g in range(1, d4.ORDER)]
    assert max(errors) > 1e-3


def test_input_size_check():
    with pytest.raises(ValueError):
        UNet(depth=4)(torch.randn(1, N_CHANNELS, 40, 40))


def test_build_model():
    assert isinstance(build_model({"model": {"name": "unet"}}), UNet)
    assert isinstance(build_model({"model": {"name": "equi", "base_channels": 2}}), EquiUNet)
    from src.models.huygens import HuygensModel

    for name in ("equi_huygens", "unet_huygens"):
        assert isinstance(build_model({"model": {"name": name, "base_channels": 2}}),
                          HuygensModel)
    with pytest.raises(ValueError):
        build_model({"model": {"name": "nope"}})
