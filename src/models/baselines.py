"""Two models without architecture of interest: the persistence baseline and the dummy CNN.

* ``Persistence`` (SPEC §4.0): tomorrow's fire = today's fire (``PrevFireMask``). No
  trainable parameter: ``train.py`` only evaluates it, through the same code path as the
  other models.
* ``DummyCNN`` (INIT_REPO §3.5): a 2-layer CNN for the dry run and the CI.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.constants import N_CHANNELS, PREV_FIRE_IDX


class Persistence(nn.Module):
    """Logit ``+logit_scale`` where ``PrevFireMask`` is on fire, ``-logit_scale`` elsewhere."""

    def __init__(self, logit_scale: float = 10.0) -> None:
        super().__init__()
        self.logit_scale = logit_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev = x[:, PREV_FIRE_IDX : PREV_FIRE_IDX + 1]
        return self.logit_scale * (2.0 * (prev > 0.5).to(x.dtype) - 1.0)


class DummyCNN(nn.Module):
    """Conv 3x3 (12 -> hidden), ReLU, Conv 3x3 (hidden -> 1): (B, 12, H, W) -> (B, 1, H, W)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(N_CHANNELS, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
