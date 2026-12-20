"""Differentiable Huygens fire-spread propagation module (Contribution B)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# 8-connected neighborhood offsets (dy, dx) in image coordinates:
# y increases downward (South), x increases rightward (East).
_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),  # NW
    (-1, 0),   # N
    (-1, 1),   # NE
    (0, -1),   # W
    (0, 1),    # E
    (1, -1),   # SW
    (1, 0),    # S
    (1, 1),    # SE
)


def _build_unit_vectors() -> torch.Tensor:
    """Return unit vectors (-d_hat) in (east, north) = (dx, -dy) coordinates.

    For a neighbor at offset (dy, dx) from x, the direction *from* neighbor (x + d)
    *to* x is (-dx, -dy) in image coordinates, which in (east, north) coordinates
    is (-dx, +dy) because north = -y.
    """
    vecs = []
    for dy, dx in _NEIGHBOR_OFFSETS:
        # Vector from x to neighbor in (east, north): (dx, -dy)
        # Opposite direction -d_hat (from neighbor to x): (-dx, dy)
        vx = float(-dx)
        vy = float(dy)
        norm = math.hypot(vx, vy)
        vecs.append((vx / norm, vy / norm))
    return torch.tensor(vecs, dtype=torch.float32)  # (8, 2)


class HuygensPropagation(nn.Module):
    """Discrete differentiable Huygens propagation on an 8-connected grid.

    Computes K steps of:
        m_{k+1}(x) = 1 - (1 - m_k(x)) * prod_{d in N_8} (1 - m_k(x + d) * p_d(x))
        p_d(x) = 1 - exp(-dt * R(x) * a_d(x))
        a_d(x) = exp(kappa * <w(x), -d_hat>)

    Optionally applies learned extinction at the end:
        m_K <- m_K * (1 - e(x))
    """

    def __init__(
        self,
        num_steps: int = 8,
        dt: float = 1.0,
        kappa: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.num_steps = num_steps
        self.dt = dt
        self.kappa = kappa
        self.eps = eps
        self.register_buffer("neg_d_hat", _build_unit_vectors(), persistent=False)

    def _shift_neighbors(self, m: torch.Tensor) -> torch.Tensor:
        """Shift m (B, 1, H, W) to gather m(x + d) for all 8 neighbors -> (B, 8, H, W)."""
        _, _, h, w = m.shape
        padded = F.pad(m, (1, 1, 1, 1), mode="constant", value=0.0)
        shifts = [
            padded[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            for dy, dx in _NEIGHBOR_OFFSETS
        ]
        return torch.cat(shifts, dim=1)

    def compute_ignition_probs(self, R: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Compute per-direction ignition probabilities p_d(x) of shape (B, 8, H, W)."""
        # w: (B, 2, H, W) in (east, north); neg_d_hat: (8, 2)
        dot = torch.einsum("bchw,dc->bdhw", w, self.neg_d_hat)
        # Clamp exponent for numerical stability
        a_d = torch.exp(torch.clamp(self.kappa * dot, min=-10.0, max=10.0))
        rate = torch.clamp(self.dt * R * a_d, min=0.0, max=50.0)
        return 1.0 - torch.exp(-rate)

    def forward(
        self,
        m0: torch.Tensor,
        R: torch.Tensor,
        w: torch.Tensor,
        e: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Propagate initial fire mask m0 for K steps.

        Args:
            m0: Initial fire mask (B, 1, H, W) in [0, 1].
            R: Local spread rate (B, 1, H, W) >= 0.
            w: Vector field (B, 2, H, W) in (east, north) components.
            e: Optional extinction probability (B, 1, H, W) in [0, 1].
            return_logits: If True, return clamped torch.logit(m_K).

        Returns:
            m_K (or logits) of shape (B, 1, H, W).
        """
        m = m0.clamp(0.0, 1.0)
        p_d = self.compute_ignition_probs(R, w)  # (B, 8, H, W)

        for _ in range(self.num_steps):
            m_nbrs = self._shift_neighbors(m)  # (B, 8, H, W)
            # Log-space product for numerical stability: log prod(1 - q) = sum log1p(-q)
            q_nbrs = (m_nbrs * p_d).clamp(0.0, 1.0 - self.eps)
            log_survive_nbrs = torch.log1p(-q_nbrs).sum(dim=1, keepdim=True)
            log_survive_self = torch.log1p(-m.clamp(0.0, 1.0 - self.eps))
            m = 1.0 - torch.exp(log_survive_self + log_survive_nbrs)
            m = m.clamp(0.0, 1.0)

        if e is not None:
            m = m * (1.0 - e.clamp(0.0, 1.0))

        if return_logits:
            return torch.logit(m.clamp(self.eps, 1.0 - self.eps))
        return m
