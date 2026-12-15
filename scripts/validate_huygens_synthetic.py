"""Full synthetic validation for HuygensPropagation .

Trains a small CNN to predict physical fields (R, w, e) from synthetic
environmental features, propagates prev_fire through HuygensPropagation,
and evaluates with masked metrics (AUC-PR, F1, IoU) and R / R* correlation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.metrics import compute_metrics
from src.models.huygens import HuygensPropagation
from src.synthetic import SyntheticFireDataset


class TinyPhysicsCNN(nn.Module):
    """Lightweight CNN predicting R (>=0), w (2D), and e ([0,1]) from 5 env channels."""

    def __init__(self, in_channels: int = 5, hidden: int = 24) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head_r = nn.Conv2d(hidden, 1, kernel_size=1)
        self.head_w = nn.Conv2d(hidden, 2, kernel_size=1)
        self.head_e = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, env: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(env)
        R = F.softplus(self.head_r(h))
        w = self.head_w(h)
        e = torch.sigmoid(self.head_e(h))
        return R, w, e


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    vx = x - x.mean()
    vy = y - y.mean()
    denom = (vx.norm() * vy.norm()).clamp(min=1e-8)
    return float((vx * vy).sum() / denom)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")

    train_ds = SyntheticFireDataset(num_samples=48, grid_size=64, use_extinction=True, seed=42)
    val_ds = SyntheticFireDataset(num_samples=24, grid_size=64, use_extinction=True, seed=123)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

    net = TinyPhysicsCNN(in_channels=5, hidden=24).to(device)
    prop = HuygensPropagation(num_steps=8, dt=1.0, kappa=1.0).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)

    # Positive class weight for imbalanced fire masks
    pos_weight = torch.tensor([5.0], device=device)

    for epoch in range(1, 16):
        net.train()
        total_loss = 0.0
        for batch in train_loader:
            x = batch["x"].to(device)          # (B, 6, 64, 64)
            target = batch["target"].to(device)  # (B, 64, 64)
            mask = batch["mask"].to(device)      # (B, 64, 64)

            env = x[:, :5]
            prev_fire = x[:, 5:6]

            opt.zero_grad()
            R, w, e = net(env)
            logits = prop(prev_fire, R, w, e=e, return_logits=True)

            loss_map = F.binary_cross_entropy_with_logits(
                logits[:, 0], target, pos_weight=pos_weight, reduction="none"
            )
            loss = loss_map[mask].mean()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())

        if epoch in (1, 5, 10, 15):
            print(f"Epoch {epoch:2d} | Train BCE: {total_loss / len(train_loader):.4f}")

    # Validation evaluation
    net.eval()
    with torch.no_grad():
        x_val = val_ds.x.to(device)
        t_val = val_ds.target.to(device)
        m_val = val_ds.mask.to(device)
        r_star = val_ds.R_star.to(device)

        env_val = x_val[:, :5]
        prev_val = x_val[:, 5:6]
        R_hat, w_hat, e_hat = net(env_val)
        logits_val = prop(prev_val, R_hat, w_hat, e=e_hat, return_logits=True)

        metrics = compute_metrics(logits_val[:, 0], t_val, mask=m_val, prev_fire=prev_val[:, 0])
        r_corr = pearson_corr(R_hat, r_star)

    print("\n--- Validation Results ---")
    for k, v in metrics.items():
        print(f"  {k:16s}: {v:.4f}")
    print(f"  {'R / R* Pearson r':16s}: {r_corr:.4f}")


if __name__ == "__main__":
    main()
