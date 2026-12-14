"""Preliminary synthetic validation for HuygensPropagation (Contribution B).

Generates synthetic fire-spread pairs (m0 -> m_K*) from a known ground-truth
spread rate R*(x) and wind field w*(x), then trains a tiny CNN end-to-end
through HuygensPropagation to verify gradient flow and R* recovery.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.huygens import HuygensPropagation


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    vx = x - x.mean()
    vy = y - y.mean()
    denom = (vx.norm() * vy.norm()).clamp(min=1e-8)
    return float((vx * vy).sum() / denom)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")

    B, H, W = 24, 32, 32
    prop = HuygensPropagation(num_steps=8, dt=1.0, kappa=1.0).to(device)

    # Synthetic spatial feature map (e.g., fuel density in [0, 1])
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H),
        torch.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    base_fuel = 0.5 + 0.4 * torch.sin(2.5 * xx) * torch.cos(2.0 * yy)  # (H, W)
    fuel = base_fuel.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W).clone()
    fuel = (fuel + 0.05 * torch.randn_like(fuel)).clamp(0.05, 1.0)

    # Ground-truth spread rate R* = 0.35 * fuel
    R_star = 0.35 * fuel

    # Constant wind per sample (east, north)
    w_star = torch.randn(B, 2, 1, 1) * 0.5
    w_star = w_star.expand(B, 2, H, W).contiguous()

    # Random initial ignition seeds
    m0 = torch.zeros(B, 1, H, W)
    for b in range(B):
        cy = int(torch.randint(8, H - 8, (1,)).item())
        cx = int(torch.randint(8, W - 8, (1,)).item())
        m0[b, 0, cy - 1 : cy + 2, cx - 1 : cx + 2] = 1.0

    with torch.no_grad():
        m_k_star = prop(m0, R_star, w_star)

    # Tiny CNN predicting R_hat from fuel
    net = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 1, kernel_size=3, padding=1),
        nn.Softplus(),
    ).to(device)

    opt = torch.optim.Adam(net.parameters(), lr=2e-2)

    init_loss = None
    final_loss = None
    for step in range(80):
        opt.zero_grad()
        R_hat = net(fuel)
        logits = prop(m0, R_hat, w_star, return_logits=True)
        loss = F.binary_cross_entropy_with_logits(logits, m_k_star)
        loss.backward()
        opt.step()

        if step == 0:
            init_loss = float(loss.item())
        final_loss = float(loss.item())

    with torch.no_grad():
        R_hat_final = net(fuel)
        # Evaluate correlation on pixels where fire actually evolved (0.01 < m_k_star < 0.99)
        active = (m_k_star > 0.01) & (m_k_star < 0.99)
        corr_active = pearson_corr(R_hat_final[active], R_star[active])
        corr_all = pearson_corr(R_hat_final, R_star)

    print(f"Initial BCE loss : {init_loss:.4f}")
    print(f"Final BCE loss   : {final_loss:.4f}")
    print(f"Pearson r (active): {corr_active:.4f}")
    print(f"Pearson r (all)   : {corr_all:.4f}")


if __name__ == "__main__":
    main()

