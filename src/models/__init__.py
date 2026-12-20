"""Model registry: ``build_model(cfg)`` reads ``cfg["model"]["name"]``.

Every model maps (B, 12, 64, 64) to a logit (B, 1, 64, 64) (INIT_REPO §2.3).
For ``equi``, ``base_channels`` counts regular fields (8 sub-channels each): about
``base_channels / sqrt(8)`` of the U-Net value for a similar parameter count.
A key set to ``None`` (``null`` in YAML) takes the model's default value.
"""

from __future__ import annotations

import torch.nn as nn

_PLANNED = ("equi_huygens", "unet_huygens")


def _get(m: dict, key: str, default):
    value = m.get(key)
    return default if value is None else value


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    name = m["name"]
    if name == "unet":
        from src.models.unet import UNet

        return UNet(base_channels=_get(m, "base_channels", 14), depth=_get(m, "depth", 4))
    if name == "equi":
        from src.models.equi_unet import EquiUNet

        return EquiUNet(base_channels=_get(m, "base_channels", 5), depth=_get(m, "depth", 4))
    if name == "persistence":
        from src.models.baselines import Persistence

        return Persistence()
    if name == "dummy":
        from src.models.baselines import DummyCNN

        return DummyCNN()
    if name in _PLANNED:
        raise NotImplementedError(f"model {name!r} is not implemented yet")
    raise ValueError(f"unknown model name {name!r}")
