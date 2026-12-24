"""Models without architecture of interest: two baselines and the dummy CNN.

* ``Persistence`` (SPEC §4.0): tomorrow's fire = today's fire (``PrevFireMask``). No
  trainable parameter: ``train.py`` only evaluates it, through the same code path as the
  other models.
* ``PositionPrior``: the training frequency of fire on day J+1 at each pixel, whatever the
  inputs. NDWS patches are centred on the fire (29 % of the new fire pixels of the train split
  lie in the central 8 x 8 pixels, 1.6 % of the area), so the position
  alone scores far above the persistence; a model only learns from its inputs what it
  scores above this baseline. No trainable parameter either: ``train.py`` fits it in
  closed form on the train split (``fit``), then evaluates it.
* ``DummyCNN`` (INIT_REPO §3.5): a 2-layer CNN for the dry run and the CI.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.constants import N_CHANNELS, PREV_FIRE_IDX, H, W


class Persistence(nn.Module):
    """Logit ``+logit_scale`` where ``PrevFireMask`` is on fire, ``-logit_scale`` elsewhere."""

    def __init__(self, logit_scale: float = 10.0) -> None:
        super().__init__()
        self.logit_scale = logit_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev = x[:, PREV_FIRE_IDX : PREV_FIRE_IDX + 1]
        return self.logit_scale * (2.0 * (prev > 0.5).to(x.dtype) - 1.0)


class PositionPrior(nn.Module):
    """Logit of the frequency of fire on day J+1 at each pixel of the training patches, the
    same map for every sample (``fit``). The map is a buffer: ``best.pt`` holds it, and the
    test evaluation needs no training data. Before ``fit``: logit 0 everywhere."""

    def __init__(self, height: int = H, width: int = W, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("logit_map", torch.zeros(1, 1, height, width))

    @torch.no_grad()
    def fit(self, loader, max_batches: int | None = None) -> None:
        """Set the map from the batches of ``loader`` (keys ``y`` and ``valid``, (B, H, W)):
        fire pixels over valid pixels, per position, clamped to [eps, 1 - eps]."""
        fire = torch.zeros(self.logit_map.shape[-2:], dtype=torch.float64)
        valid = torch.zeros_like(fire)
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            v = batch["valid"].bool()
            fire += ((batch["y"] > 0.5) & v).sum(0).double()
            valid += v.sum(0).double()
        freq = (fire / valid.clamp_min(1.0)).clamp(self.eps, 1.0 - self.eps)
        self.logit_map.copy_(torch.logit(freq).to(self.logit_map)[None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit_map.to(x.dtype).expand(x.shape[0], -1, -1, -1)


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
