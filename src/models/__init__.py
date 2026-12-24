"""Model registry: ``build_model(cfg)`` reads ``cfg["model"]["name"]``.

Every model maps (B, 12, 64, 64) to a logit (B, 1, 64, 64) (INIT_REPO §2.3).
For ``equi``, ``base_channels`` counts regular fields (8 sub-channels each): about
``base_channels / sqrt(8)`` of the U-Net value for a similar parameter count.
A key set to ``None`` (``null`` in YAML) takes the model's default value.
``logit_bias_init`` (``unet``, ``equi``) sets the initial bias of the logit head, ``e_init``
(Huygens models, with extinction) the initial extinction; the other models ignore them.

Huygens models (contribution B): ``HuygensModel`` = physics encoder + propagation over
``K`` steps from ``PrevFireMask``. ``equi_huygens`` uses the equivariant encoder (A + B),
``unet_huygens`` the standard U-Net one (B alone). Defaults: ``K = 16`` (86 % of the new
ignitions of the validation set lie within 16 pixels of the day-J fire, 67 % within 8),
extinction on (74 % of the day-J fire pixels are out at J+1), no spontaneous ignition.
"""

from __future__ import annotations

import torch.nn as nn


def _get(m: dict, key: str, default):
    value = m.get(key)
    return default if value is None else value


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    name = m["name"]
    if name == "unet":
        from src.models.unet import UNet

        return UNet(base_channels=_get(m, "base_channels", 14), depth=_get(m, "depth", 4),
                    bias_init=_get(m, "logit_bias_init", 0.0))
    if name == "equi":
        from src.models.equi_unet import EquiUNet

        return EquiUNet(base_channels=_get(m, "base_channels", 5), depth=_get(m, "depth", 4),
                        bias_init=_get(m, "logit_bias_init", 0.0))
    if name == "persistence":
        from src.models.baselines import Persistence

        return Persistence()
    if name == "position":
        from src.models.baselines import PositionPrior

        return PositionPrior()
    if name == "dummy":
        from src.models.baselines import DummyCNN

        return DummyCNN()
    if name in ("equi_huygens", "unet_huygens"):
        from src.models.huygens import HuygensModel

        physics = {
            "depth": _get(m, "depth", 4),
            "extinction": _get(m, "extinction", True),
            "spot_ignition": _get(m, "spot_ignition", False),
            "e_init": _get(m, "e_init", 0.1),
        }
        if name == "equi_huygens":
            from src.models.equi_unet import EquiPhysicsEncoder

            encoder = EquiPhysicsEncoder(base_channels=_get(m, "base_channels", 5), **physics)
        else:
            from src.models.unet import UNetPhysicsEncoder

            encoder = UNetPhysicsEncoder(base_channels=_get(m, "base_channels", 14), **physics)
        return HuygensModel(encoder, num_steps=_get(m, "K", 16), kappa=_get(m, "kappa", 1.0))
    raise ValueError(f"unknown model name {name!r}")
