"""Differentiable Huygens fire-spread propagation module (Contribution B)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import PREV_FIRE_IDX

# Bound of the returned logits. Only pixels out of reach of the fire (exactly m = 0, no
# gradient path anyway) or with |logit| > 30 are clamped.
LOGIT_MAX = 30.0
# Smallest log-survival magnitude kept: log(-expm1(ls)) is -inf at ls = 0 (m = 0), and its
# derivative is infinite there; clamping ls to <= -_TINY keeps both finite (gradient 0).
_TINY = 1e-30
# Upper bound of e and s: log1p(-1) = -inf, with an infinite gradient. 1 - 1e-7 is the
# float32 value just below 1 (1 - 6e-8 after rounding): e = 1 still gives m < 1e-6.
_P_MAX = 1.0 - 1e-7


def _log_one_minus_exp(ls: torch.Tensor) -> torch.Tensor:
    """``log(1 - exp(ls))`` for ``ls <= 0``, i.e. ``log m`` from ``log(1 - m)``."""
    return torch.log(-torch.expm1(ls.clamp(max=-_TINY)))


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
        return -torch.expm1(-rate)  # 1 - exp(-rate), exact for small rates

    def log_probs(
        self,
        m0: torch.Tensor,
        R: torch.Tensor,
        w: torch.Tensor,
        e: Optional[torch.Tensor] = None,
        s: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(log m, log(1 - m))`` of the final fire probability, both (B, 1, H, W).

        The propagation carries the log-survival ``ls = log(1 - m)`` from one step to the
        next and recovers ``m = -expm1(ls)``, exact for small probabilities (``1 - exp(ls)``
        rounds every probability below ~6e-8 to 0 in float32). Then, in log space:

        * extinction: ``m <- m * (1 - e)``;
        * spontaneous ignition: ``1 - m <- (1 - m) * (1 - s)``.
        """
        ls = torch.log1p(-m0.clamp(0.0, 1.0 - self.eps))
        p_d = self.compute_ignition_probs(R, w)  # (B, 8, H, W)

        for _ in range(self.num_steps):
            m_nbrs = self._shift_neighbors(-torch.expm1(ls))  # (B, 8, H, W)
            # Log-space product for numerical stability: log prod(1 - q) = sum log1p(-q)
            q_nbrs = (m_nbrs * p_d).clamp(0.0, 1.0 - self.eps)
            ls = ls + torch.log1p(-q_nbrs).sum(dim=1, keepdim=True)

        log_1m = ls
        log_m = _log_one_minus_exp(ls)
        if e is not None:
            e = e.clamp(_TINY, _P_MAX)
            # 1 - m (1 - e) = (1 - m) + m e
            log_1m = torch.logaddexp(log_1m, log_m + torch.log(e))
            log_m = log_m + torch.log1p(-e)
        if s is not None:
            log_1m = log_1m + torch.log1p(-s.clamp(0.0, _P_MAX))
            log_m = _log_one_minus_exp(log_1m)
        return log_m, log_1m

    def forward(
        self,
        m0: torch.Tensor,
        R: torch.Tensor,
        w: torch.Tensor,
        e: Optional[torch.Tensor] = None,
        s: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Propagate initial fire mask m0 for K steps.

        Args:
            m0: Initial fire mask (B, 1, H, W) in [0, 1].
            R: Local spread rate (B, 1, H, W) >= 0.
            w: Vector field (B, 2, H, W) in (east, north) components.
            e: Optional extinction probability (B, 1, H, W) in [0, 1].
            s: Optional spontaneous ignition probability (B, 1, H, W) in [0, 1].
            return_logits: If True, return ``logit(m_K)``, computed in log space and
                clamped to ``[-LOGIT_MAX, LOGIT_MAX]``.

        Returns:
            m_K (or logits) of shape (B, 1, H, W).
        """
        log_m, log_1m = self.log_probs(m0, R, w, e, s)
        if return_logits:
            return (log_m - log_1m).clamp(-LOGIT_MAX, LOGIT_MAX)
        return torch.exp(log_m)


class HuygensModel(nn.Module):
    """Model B: physics encoder + Huygens propagation. (B, 12, H, W) -> logit (B, 1, H, W).

    The encoder maps ``x`` to the dict of physical fields ``{"R", "w"[, "e"][, "s"]}``
    (``EquiPhysicsEncoder`` for A + B, ``UNetPhysicsEncoder`` for B alone); the propagation
    starts from ``m0 = PrevFireMask``, read in ``x`` (in {0, 1} after normalization).

    ``kappa`` and ``dt`` are fixed: they are redundant with the norm of ``w`` and the scale
    of ``R``, both learned.
    """

    def __init__(
        self,
        encoder: nn.Module,
        num_steps: int = 16,
        kappa: float = 1.0,
        dt: float = 1.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.propagation = HuygensPropagation(num_steps=num_steps, dt=dt, kappa=kappa)

    @staticmethod
    def initial_fire(x: torch.Tensor) -> torch.Tensor:
        return x[:, PREV_FIRE_IDX : PREV_FIRE_IDX + 1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x)
        return self.propagation(self.initial_fire(x), f["R"], f["w"], e=f.get("e"),
                                s=f.get("s"), return_logits=True)

    @torch.no_grad()
    def physical_fields(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fields predicted by the encoder (``R``, ``w``, ``e``, ``s`` if present), the
        initial fire ``m0`` and the predicted probability ``m``, all (B, C, H, W)."""
        f = dict(self.encoder(x))
        f["m0"] = self.initial_fire(x)
        f["m"] = self.propagation(f["m0"], f["R"], f["w"], e=f.get("e"), s=f.get("s"))
        return f
