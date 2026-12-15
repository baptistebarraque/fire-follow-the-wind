"""D4-equivariant building blocks in pure PyTorch (group convolutions, Cohen & Welling 2016).

Tensor layout
-------------
* Input of the network: ``(B, C_in, H, W)`` with scalar channels and (u, v) vector pairs,
  transformed by ``d4.apply_d4``.
* Hidden features (regular representation): ``(B, C, 8, H, W)``: ``C`` fields, each with
  one sub-channel per group element, transformed by ``d4.act_regular``. The tensor is
  flattened to ``(B, 8C, H, W)`` (field-major: channel ``c * 8 + h``) only to call
  ``F.conv2d``.

Each layer satisfies ``layer(g . x) == g . layer(x)`` for the 8 elements of D4, with the
actions of ``src/d4.py``. This is checked in ``tests/test_equivariance.py``.

How equivariance is obtained
----------------------------
The filter used for output sub-channel ``g`` is the learned filter transformed by ``g``
with the *same* action as the data:

* ``LiftingConv``: ``W_g = apply_d4(W, g)`` (rotate/flip the filter and rotate its (u, v)
  input channels by the 2x2 matrix of ``g``);
* ``GroupConv``: ``Psi_g = act_regular(Psi, g)`` (rotate/flip the filter and permute its 8
  input sub-channels with the D4 multiplication table).

The 8 transformed filters are stacked into a single kernel, so each layer is one
``F.conv2d`` call. Biases are shared by the 8 sub-channels of a field.

Constraints: odd kernel sizes with "same" zero padding, square inputs, and even spatial
sizes before each 2x2 pooling (64 -> 32 -> 16 -> 8 -> 4).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import d4
from src.constants import N_CHANNELS, VECTOR_IDX

ORDER = d4.ORDER


def _check_kernel_size(kernel_size: int) -> None:
    if kernel_size % 2 != 1:
        raise ValueError(f"kernel_size must be odd for exact equivariance, got {kernel_size}")


def _flatten_group(x: torch.Tensor) -> torch.Tensor:
    """(B, C, 8, H, W) -> (B, 8C, H, W)."""
    b, c, g, h, w = x.shape
    return x.reshape(b, c * g, h, w)


def _unflatten_group(x: torch.Tensor) -> torch.Tensor:
    """(B, 8C, H, W) -> (B, C, 8, H, W)."""
    b, cg, h, w = x.shape
    return x.reshape(b, cg // ORDER, ORDER, h, w)


def _check_regular(x: torch.Tensor) -> None:
    if x.dim() != 5 or x.shape[2] != ORDER:
        raise ValueError(f"expected a regular field (B, C, {ORDER}, H, W), got {tuple(x.shape)}")


class LiftingConv(nn.Module):
    """Input layer: scalar + vector fields (B, C_in, H, W) -> regular fields (B, C_out, 8, H, W).

    One learned filter ``W`` of shape ``(C_out, C_in, k, k)``. For each group element ``g``
    the filter ``apply_d4(W, g, vector_idx)`` is used: spatial rotation/flip of ``W``, and
    the two input channels of the wind pair are mixed by the 2x2 matrix of ``g``.

    Args:
        in_channels: number of input channels (12 for NDWS, ``CHANNELS`` order).
        out_channels: number of regular output fields (each has 8 sub-channels).
        kernel_size: odd filter size.
        vector_idx: indices (iu, iv) of the wind channels in the input, or ``None`` if every
            input channel is a scalar (no wind, or wind deliberately treated as two scalars).
        bias: one bias per output field, shared by its 8 sub-channels.
    """

    def __init__(
        self,
        in_channels: int = N_CHANNELS,
        out_channels: int = 16,
        kernel_size: int = 3,
        vector_idx: tuple[int, int] | None = VECTOR_IDX,
        bias: bool = True,
    ) -> None:
        super().__init__()
        _check_kernel_size(kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.vector_idx = None if vector_idx is None else tuple(vector_idx)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        fan_in = self.in_channels * self.kernel_size**2
        nn.init.normal_(self.weight, std=math.sqrt(2.0 / fan_in))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def expanded_kernel(self) -> torch.Tensor:
        """Stacked kernel ``(8 * C_out, C_in, k, k)``, field-major (row ``c * 8 + g``)."""
        if self.vector_idx is None:
            kernels = [d4.transform_spatial(self.weight, g) for g in range(ORDER)]
        else:
            kernels = [d4.apply_d4(self.weight, g, self.vector_idx) for g in range(ORDER)]
        k = self.kernel_size
        return torch.stack(kernels, dim=1).reshape(
            self.out_channels * ORDER, self.in_channels, k, k
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected (B, {self.in_channels}, H, W), got {tuple(x.shape)}")
        out = _unflatten_group(F.conv2d(x, self.expanded_kernel(), padding=self.kernel_size // 2))
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1)
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"vector_idx={self.vector_idx}, bias={self.bias is not None}"
        )


class GroupConv(nn.Module):
    """Group convolution: regular fields (B, C_in, 8, H, W) -> (B, C_out, 8, H, W).

    One learned filter ``Psi`` of shape ``(C_out, C_in, 8, k, k)``. For each group element
    ``g`` the filter ``act_regular(Psi, g)`` is used:
    ``Psi_g(h, y) = Psi(g^-1 h, g^-1 y)`` (spatial rotation/flip and permutation of the 8
    input sub-channels).

    Parameters: ``C_out * C_in * 8 * k^2``, i.e. 8 times a standard convolution with the
    same number of fields; the compute cost is that of a standard convolution with
    ``8 * C_in`` inputs and ``8 * C_out`` outputs.

    Args:
        in_channels: number of regular input fields.
        out_channels: number of regular output fields.
        kernel_size: odd filter size (1 gives a pointwise group convolution).
        bias: one bias per output field, shared by its 8 sub-channels.
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, bias: bool = True
    ) -> None:
        super().__init__()
        _check_kernel_size(kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, ORDER, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        fan_in = self.in_channels * ORDER * self.kernel_size**2
        nn.init.normal_(self.weight, std=math.sqrt(2.0 / fan_in))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def expanded_kernel(self) -> torch.Tensor:
        """Stacked kernel ``(8 * C_out, 8 * C_in, k, k)``, field-major on both axes."""
        kernels = [d4.act_regular(self.weight, g) for g in range(ORDER)]
        k = self.kernel_size
        return torch.stack(kernels, dim=1).reshape(
            self.out_channels * ORDER, self.in_channels * ORDER, k, k
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input fields, got {x.shape[1]}")
        out = F.conv2d(_flatten_group(x), self.expanded_kernel(), padding=self.kernel_size // 2)
        out = _unflatten_group(out)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1)
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"bias={self.bias is not None}"
        )


class GroupBatchNorm(nn.BatchNorm3d):
    """Batch norm on regular fields (B, C, 8, H, W).

    ``BatchNorm3d`` treats the group axis as a depth axis: mean, variance and the affine
    parameters are shared by the 8 sub-channels of a field, which keeps equivariance
    (per-sub-channel statistics would break it).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        return super().forward(x)


class GroupMaxPool2d(nn.Module):
    """2x2 max pooling on regular fields; exactly equivariant on even spatial sizes."""

    def __init__(self, kernel_size: int = 2) -> None:
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        h, w = x.shape[-2:]
        if h % self.kernel_size or w % self.kernel_size:
            raise ValueError(
                f"spatial size {(h, w)} must be divisible by {self.kernel_size} "
                "for exact equivariance"
            )
        return _unflatten_group(F.max_pool2d(_flatten_group(x), self.kernel_size))

    def extra_repr(self) -> str:
        return f"kernel_size={self.kernel_size}"


class GroupUpsample(nn.Module):
    """Spatial upsampling of regular fields (no learned weights, unlike ``ConvTranspose2d``).

    ``nearest`` and ``bilinear`` (with ``align_corners=False``) are symmetric under 90°
    rotations and flips, hence exactly equivariant.
    """

    def __init__(self, scale_factor: int = 2, mode: str = "nearest") -> None:
        super().__init__()
        if mode not in ("nearest", "bilinear"):
            raise ValueError(f"mode must be 'nearest' or 'bilinear', got {mode!r}")
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        kwargs = {"align_corners": False} if self.mode == "bilinear" else {}
        out = F.interpolate(
            _flatten_group(x), scale_factor=self.scale_factor, mode=self.mode, **kwargs
        )
        return _unflatten_group(out)

    def extra_repr(self) -> str:
        return f"scale_factor={self.scale_factor}, mode={self.mode!r}"


class RegularToVector(nn.Module):
    """Regular fields -> vector fields: (B, C, 8, H, W) -> (B, 2C, H, W).

    ``w_c(x) = sum_h M_h e1 f_c(h, x)``: each sub-channel ``h`` votes for the direction
    ``M_h e1`` (east, north, west, south, ...) with weight ``f_c(h, x)``. The output transforms
    with ``d4.act_vector``. Output channels are ``(u_0, v_0, u_1, v_1, ...)``.

    A bias shared by the 8 sub-channels cancels out (the 8 directions sum to zero), so the
    layer feeding this one needs no bias.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("directions", d4.MATRICES[:, :, 0].clone(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        b, c, _, h, w = x.shape
        out = torch.einsum("gk,bcgij->bckij", self.directions.to(x.dtype), x)
        return out.reshape(b, 2 * c, h, w)


class GroupPool(nn.Module):
    """Pooling over the group axis: (B, C, 8, H, W) -> (B, C, H, W).

    A permutation of the 8 sub-channels does not change their mean (or max), so the output
    is made of invariant scalar fields: it transforms with ``d4.transform_spatial`` only.
    """

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        if mode not in ("mean", "max"):
            raise ValueError(f"mode must be 'mean' or 'max', got {mode!r}")
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_regular(x)
        return x.mean(dim=2) if self.mode == "mean" else x.amax(dim=2)

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}"
