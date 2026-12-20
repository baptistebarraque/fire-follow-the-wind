"""Synthetic wildfire spread dataset with known ground-truth R*, w*, and e*.

Generates (C, 64, 64) input tensors, (64, 64) target masks, and (64, 64) valid
pixel masks matching the project data contract, along with the ground-truth
physical fields R*, w*, and e* for correlation and ablation studies.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.utils.data import Dataset

from src.models.huygens import HuygensPropagation


class SyntheticFireDataset(Dataset):
    """Stochastic cellular-automaton wildfire dataset with known R*, w*, e*.

    Input channels (C=6, 64, 64):
        0: fuel (normalized in [0, 1])
        1: terrain_x (eastward slope)
        2: terrain_y (northward slope)
        3: wind_u (eastward component)
        4: wind_v (northward component)
        5: prev_fire (PrevFireMask at day J in {0, 1})
    """

    CHANNEL_NAMES: Tuple[str, ...] = (
        "fuel",
        "terrain_x",
        "terrain_y",
        "wind_u",
        "wind_v",
        "prev_fire",
    )

    def __init__(
        self,
        num_samples: int = 256,
        grid_size: int = 64,
        num_steps: int = 8,
        dt: float = 1.0,
        kappa: float = 1.0,
        use_extinction: bool = True,
        stochastic: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.use_extinction = use_extinction
        self.stochastic = stochastic

        rng = torch.Generator().manual_seed(seed)
        prop = HuygensPropagation(num_steps=num_steps, dt=dt, kappa=kappa)

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size),
            torch.linspace(-1.0, 1.0, grid_size),
            indexing="ij",
        )

        xs = []
        targets = []
        masks = []
        r_stars = []
        w_stars = []
        e_stars = []

        for _ in range(num_samples):
            # Smooth random spatial fuel & terrain
            phase_x = float(torch.rand(1, generator=rng).item() * 3.14)
            phase_y = float(torch.rand(1, generator=rng).item() * 3.14)
            fuel = 0.5 + 0.35 * torch.sin(2.5 * xx + phase_x) * torch.cos(2.0 * yy + phase_y)
            noise = 0.05 * torch.randn((grid_size, grid_size), generator=rng)
            fuel = (fuel + noise).clamp(0.05, 1.0)

            terrain_x = 0.2 * torch.cos(2.0 * xx + phase_x)
            terrain_y = 0.2 * torch.sin(2.0 * yy + phase_y)

            # Spatially uniform wind per sample (u=east, v=north)
            u_val = float((torch.randn(1, generator=rng) * 0.6).item())
            v_val = float((torch.randn(1, generator=rng) * 0.6).item())
            wind_u = torch.full((grid_size, grid_size), u_val)
            wind_v = torch.full((grid_size, grid_size), v_val)

            # Initial fire seeds (1 to 3 small patches)
            prev_fire = torch.zeros(grid_size, grid_size)
            n_seeds = int(torch.randint(1, 4, (1,), generator=rng).item())
            for _ in range(n_seeds):
                cy = int(torch.randint(10, grid_size - 10, (1,), generator=rng).item())
                cx = int(torch.randint(10, grid_size - 10, (1,), generator=rng).item())
                prev_fire[cy - 1 : cy + 2, cx - 1 : cx + 2] = 1.0

            # Ground-truth physical fields
            R_star = (0.35 * fuel).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            w_star = torch.stack([wind_u, wind_v], dim=0).unsqueeze(0)  # (1, 2, H, W)
            if use_extinction:
                e_star = (0.15 * (1.0 - fuel)).unsqueeze(0).unsqueeze(0)
            else:
                e_star = torch.zeros(1, 1, grid_size, grid_size)

            with torch.no_grad():
                probs = prop(
                    prev_fire.unsqueeze(0).unsqueeze(0),
                    R_star,
                    w_star,
                    e=e_star if use_extinction else None,
                )[0, 0]

            if stochastic:
                target = torch.bernoulli(probs, generator=rng)
            else:
                target = probs

            valid_mask = torch.ones(grid_size, grid_size, dtype=torch.bool)
            x = torch.stack([fuel, terrain_x, terrain_y, wind_u, wind_v, prev_fire], dim=0)

            xs.append(x)
            targets.append(target)
            masks.append(valid_mask)
            r_stars.append(R_star[0])
            w_stars.append(w_star[0])
            e_stars.append(e_star[0])

        self.x = torch.stack(xs, dim=0)            # (N, 6, H, W)
        self.target = torch.stack(targets, dim=0)  # (N, H, W)
        self.mask = torch.stack(masks, dim=0)      # (N, H, W)
        self.R_star = torch.stack(r_stars, dim=0)  # (N, 1, H, W)
        self.w_star = torch.stack(w_stars, dim=0)  # (N, 2, H, W)
        self.e_star = torch.stack(e_stars, dim=0)  # (N, 1, H, W)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.x[idx],
            "target": self.target[idx],
            "mask": self.mask[idx],
            "R_star": self.R_star[idx],
            "w_star": self.w_star[idx],
            "e_star": self.e_star[idx],
        }
