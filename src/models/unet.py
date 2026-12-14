"""Baseline U-Net (Ronneberger et al., 2015) for next-day fire mask prediction.

Its structure is mirrored layer by layer by ``EquiBackbone`` (``equi_unet.py``): same depth,
same blocks, same normalization, same upsampling. Only the layers differ (standard vs D4
group convolutions), so that the comparison between the two models is fair.

Structure (``depth = 4``, ``base_channels = c``)::

    input (B, 12, 64, 64)
    inc      DoubleConv(12 -> c)                    64x64  ── skip 0
    down 1   MaxPool, DoubleConv(c -> 2c)           32x32  ── skip 1
    down 2   MaxPool, DoubleConv(2c -> 4c)          16x16  ── skip 2
    down 3   MaxPool, DoubleConv(4c -> 8c)           8x8   ── skip 3
    down 4   MaxPool, DoubleConv(8c -> 16c)          4x4   (bottleneck)
    up 4     Upsample, concat skip 3, DoubleConv(16c + 8c -> 8c)   8x8
    up 3     Upsample, concat skip 2, DoubleConv(8c + 4c -> 4c)   16x16
    up 2     Upsample, concat skip 1, DoubleConv(4c + 2c -> 2c)   32x32
    up 1     Upsample, concat skip 0, DoubleConv(2c + c -> c)     64x64
    head     Conv 1x1 (c -> 1)  -> logit (B, 1, 64, 64)

``DoubleConv`` = (Conv 3x3 without bias, BatchNorm, ReLU) x 2. Upsampling is bilinear and has
no weights (no transposed convolution).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.constants import N_CHANNELS


def _check_size(x: torch.Tensor, depth: int) -> None:
    h, w = x.shape[-2:]
    if h % 2**depth or w % 2**depth:
        raise ValueError(f"spatial size {(h, w)} must be divisible by 2**depth = {2**depth}")


class DoubleConv(nn.Sequential):
    """(Conv 3x3, BatchNorm, ReLU) x 2: (B, C_in, H, W) -> (B, C_out, H, W)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNetBackbone(nn.Module):
    """U-Net encoder-decoder: (B, C_in, H, W) -> features (B, base_channels, H, W).

    Args:
        in_channels: number of input channels.
        base_channels: channels at full resolution; doubled at each level.
        depth: number of 2x2 poolings (H and W must be divisible by ``2**depth``).
        up_mode: ``"bilinear"`` or ``"nearest"``.
    """

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        base_channels: int = 14,
        depth: int = 4,
        up_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        widths = [base_channels * 2**i for i in range(depth + 1)]
        self.depth = depth
        self.out_channels = widths[0]
        self.inc = DoubleConv(in_channels, widths[0])
        self.down = nn.ModuleList(DoubleConv(widths[i], widths[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(
            DoubleConv(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth))
        )
        self.pool = nn.MaxPool2d(2)
        kwargs = {"align_corners": False} if up_mode == "bilinear" else {}
        self.upsample = nn.Upsample(scale_factor=2, mode=up_mode, **kwargs)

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


class UNet(nn.Module):
    """Baseline model: ``UNetBackbone`` + 1x1 convolution -> logit (B, 1, H, W)."""

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        base_channels: int = 14,
        depth: int = 4,
        up_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        self.backbone = UNetBackbone(in_channels, base_channels, depth, up_mode)
        self.head = nn.Conv2d(self.backbone.out_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
