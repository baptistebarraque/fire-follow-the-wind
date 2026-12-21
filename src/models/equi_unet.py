"""D4-equivariant U-Net (contribution A, SPEC §4.1) and its heads, in pure PyTorch.

``EquiBackbone`` mirrors ``UNetBackbone`` (``unet.py``) layer by layer, with every layer
replaced by its equivariant version (``equi_layers.py``):

==========================  =========================================
``UNetBackbone``            ``EquiBackbone``
==========================  =========================================
first Conv 3x3              ``LiftingConv`` (wind = vector field)
Conv 3x3                    ``GroupConv``
BatchNorm2d                 ``GroupBatchNorm`` (stats shared by 8)
ReLU                        ReLU
MaxPool2d(2)                ``GroupMaxPool2d``
Upsample(x2, bilinear)      ``GroupUpsample``
concat on channels          concat on fields (group axis kept)
==========================  =========================================

``base_channels`` counts regular **fields** (8 sub-channels each). A group convolution between
``a`` and ``b`` fields has ``8ab`` weights per kernel position, against ``ab`` for a standard
convolution between ``a`` and ``b`` channels: ``c / sqrt(8)`` fields give about as many
parameters as ``c`` channels (Cohen & Welling, 2016). Default: 5 fields (~1.5 M parameters),
matching the 14-channel baseline U-Net.

Heads on top of the backbone features (B, C, 8, H, W):

* ``LogitHead``: fire logit (B, 1, H, W), invariant scalar field. Model A = ``EquiUNet``.
* ``PhysicsHead``: physical fields for the Huygens propagation module (model A + B):
  speed ``R`` (scalar, >= 0), push direction ``w`` (vector), extinction ``e`` (scalar, [0, 1]),
  spontaneous ignition ``s`` (scalar, [0, 1], optional).
  ``EquiPhysicsEncoder`` = backbone + ``PhysicsHead``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import N_CHANNELS, VECTOR_IDX
from src.models.equi_layers import (
    GroupBatchNorm,
    GroupConv,
    GroupMaxPool2d,
    GroupPool,
    GroupUpsample,
    LiftingConv,
    RegularToVector,
)


def _check_size(x: torch.Tensor, depth: int) -> None:
    h, w = x.shape[-2:]
    if h != w:
        raise ValueError(f"D4 equivariance needs square inputs, got {(h, w)}")
    if h % 2**depth:
        raise ValueError(f"spatial size {h} must be divisible by 2**depth = {2**depth}")


class EquiDoubleConv(nn.Sequential):
    """(GroupConv 3x3 without bias, GroupBatchNorm, ReLU) x 2.

    With ``lifting=True`` the first convolution is a ``LiftingConv``: input (B, C_in, H, W)
    with scalar channels and the wind pair ``vector_idx``. Otherwise input (B, C_in, 8, H, W).
    Output: (B, C_out, 8, H, W).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        lifting: bool = False,
        vector_idx: tuple[int, int] | None = VECTOR_IDX,
    ) -> None:
        if lifting:
            first = LiftingConv(in_channels, out_channels, 3, vector_idx=vector_idx, bias=False)
        else:
            first = GroupConv(in_channels, out_channels, 3, bias=False)
        super().__init__(
            first,
            GroupBatchNorm(out_channels),
            nn.ReLU(inplace=True),
            GroupConv(out_channels, out_channels, 3, bias=False),
            GroupBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )


class EquiBackbone(nn.Module):
    """Equivariant U-Net encoder-decoder: (B, C_in, H, W) -> features (B, C, 8, H, W).

    Same structure as ``UNetBackbone``. Equivariance:
    ``backbone(apply_d4(x, g)) == act_regular(backbone(x), g)`` for the 8 elements of D4.

    Args:
        in_channels: number of input channels (12, ``CHANNELS`` order).
        base_channels: number of regular fields at full resolution; doubled at each level.
        depth: number of 2x2 poolings (square input, side divisible by ``2**depth``).
        vector_idx: input indices of the wind pair (u, v), or ``None``.
        up_mode: ``"bilinear"`` or ``"nearest"``.
    """

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        base_channels: int = 5,
        depth: int = 4,
        vector_idx: tuple[int, int] | None = VECTOR_IDX,
        up_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        widths = [base_channels * 2**i for i in range(depth + 1)]
        self.depth = depth
        self.out_channels = widths[0]
        self.inc = EquiDoubleConv(in_channels, widths[0], lifting=True, vector_idx=vector_idx)
        self.down = nn.ModuleList(EquiDoubleConv(widths[i], widths[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(
            EquiDoubleConv(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth))
        )
        self.pool = GroupMaxPool2d(2)
        self.upsample = GroupUpsample(2, up_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_size(x, self.depth)
        h = self.inc(x)
        skips = []
        for block in self.down:
            skips.append(h)
            h = block(self.pool(h))
        for block in self.up:
            h = block(torch.cat([self.upsample(h), skips.pop()], dim=1))
        return h


class LogitHead(nn.Module):
    """Fire logit: GroupConv 1x1 (C -> 1 field), mean over the 8 sub-channels.

    (B, C, 8, H, W) -> (B, 1, H, W). The output is an invariant scalar field: it transforms
    with ``d4.transform_spatial`` (same as the target mask).

    ``bias_init``: initial bias of the output field, shared by its 8 sub-channels, hence
    added as is to the logit (the mean over the group keeps it).
    """

    def __init__(self, in_channels: int, bias_init: float = 0.0) -> None:
        super().__init__()
        self.conv = GroupConv(in_channels, 1, 1)
        nn.init.constant_(self.conv.bias, bias_init)
        self.pool = GroupPool("mean")

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(f))


def _inverse_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class PhysicsHead(nn.Module):
    """Physical fields for the Huygens propagation module (SPEC §4.2).

    Input: backbone features (B, C, 8, H, W). Output dict:

    * ``R`` (B, 1, H, W): local spread rate, ``softplus`` (>= 0), invariant scalar field;
    * ``w`` (B, 2, H, W): push direction (u, v), vector field (``d4.act_vector``);
    * ``e`` (B, 1, H, W): extinction in [0, 1], ``sigmoid``, only if ``extinction``;
    * ``s`` (B, 1, H, W): spontaneous ignition in [0, 1], ``sigmoid``, only if
      ``spot_ignition`` (fire appearing away from the propagated front).

    At initialization the weights of the ``R``, ``e`` and ``s`` convolutions are zero, so
    that ``R = r_init``, ``e = e_init`` and ``s = s_init`` everywhere: a slow fire with little
    extinction and almost no spontaneous ignition, which keeps the propagation stable at the
    start of training.

    Args:
        in_channels: number of backbone output fields.
        extinction: also predict ``e``.
        r_init: initial value of ``R``.
        e_init: initial value of ``e``.
        spot_ignition: also predict ``s``.
        s_init: initial value of ``s``.
    """

    def __init__(
        self,
        in_channels: int,
        extinction: bool = False,
        r_init: float = 0.1,
        e_init: float = 0.1,
        spot_ignition: bool = False,
        s_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.extinction = extinction
        self.spot_ignition = spot_ignition
        self.pool = GroupPool("mean")
        self.r_conv = GroupConv(in_channels, 1, 1)
        self.w_conv = GroupConv(in_channels, 1, 1, bias=False)  # a shared bias cancels in w
        self.to_vector = RegularToVector()
        nn.init.zeros_(self.r_conv.weight)
        nn.init.constant_(self.r_conv.bias, _inverse_softplus(r_init))
        if extinction:
            self.e_conv = GroupConv(in_channels, 1, 1)
            nn.init.zeros_(self.e_conv.weight)
            nn.init.constant_(self.e_conv.bias, math.log(e_init / (1.0 - e_init)))
        if spot_ignition:
            self.s_conv = GroupConv(in_channels, 1, 1)
            nn.init.zeros_(self.s_conv.weight)
            nn.init.constant_(self.s_conv.bias, math.log(s_init / (1.0 - s_init)))

    def forward(self, f: torch.Tensor) -> dict[str, torch.Tensor]:
        fields = {
            "R": F.softplus(self.pool(self.r_conv(f))),
            "w": self.to_vector(self.w_conv(f)),
        }
        if self.extinction:
            fields["e"] = torch.sigmoid(self.pool(self.e_conv(f)))
        if self.spot_ignition:
            fields["s"] = torch.sigmoid(self.pool(self.s_conv(f)))
        return fields


class EquiUNet(nn.Module):
    """Model A: ``EquiBackbone`` + ``LogitHead``. (B, 12, H, W) -> logit (B, 1, H, W).

    Equivariance: ``model(apply_d4(x, g)) == apply_d4_target(model(x), g)``.
    ``bias_init``: initial bias of the logit, as in ``UNet``.
    """

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        base_channels: int = 5,
        depth: int = 4,
        vector_idx: tuple[int, int] | None = VECTOR_IDX,
        up_mode: str = "bilinear",
        bias_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = EquiBackbone(in_channels, base_channels, depth, vector_idx, up_mode)
        self.head = LogitHead(self.backbone.out_channels, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class EquiPhysicsEncoder(nn.Module):
    """Encoder of model A + B: ``EquiBackbone`` + ``PhysicsHead``.

    ``forward(x)`` returns the dict of physical fields ``{"R", "w"[, "e"][, "s"]}`` (see
    ``PhysicsHead``); the Huygens propagation module (``huygens.py``) turns them into the
    next-day fire probability starting from ``PrevFireMask``. ``e_init``: initial
    extinction (``model.e_init``), as in ``PhysicsHead``.
    """

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        base_channels: int = 5,
        depth: int = 4,
        extinction: bool = False,
        vector_idx: tuple[int, int] | None = VECTOR_IDX,
        up_mode: str = "bilinear",
        spot_ignition: bool = False,
        e_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = EquiBackbone(in_channels, base_channels, depth, vector_idx, up_mode)
        self.head = PhysicsHead(self.backbone.out_channels, extinction, e_init=e_init,
                                spot_ignition=spot_ignition)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.backbone(x))
