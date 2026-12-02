"""Segmentation-conditioned regional reasoning, equations (4)--(10)."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .kan import KANLinear


class KV_MoE(nn.Module):
    """Route 64 regional descriptors to a shared pool of eight KAN experts.

    ``F`` is the WRT-FPN feature volume and ``S`` contains background/WT
    logits. Hidden width, spline basis and dropout are constructor parameters.
    Capacity overflow keeps assignments in minibatch/block order.
    """

    def __init__(
        self,
        in_channels: int,
        seg_channels: int = 2,
        *,
        expert_hidden: int | None = None,
        dropout_rate: float = 0.5,
        grid_size: int = 5,
        spline_order: int = 3,
    ) -> None:
        super().__init__()
        if seg_channels != 2:
            raise ValueError("S contains two channels: background and WT.")
        self.E, self.k, self.tau = 8, 2, 1.0
        self.grid = (4, 4, 4)
        self.P = math.prod(self.grid)
        channels = in_channels + seg_channels
        if expert_hidden is None:
            expert_hidden = max(4, int(channels * 2 / 3))
        self.LN_r = nn.LayerNorm(channels)
        self.LN_h = nn.LayerNorm(channels)
        self.router = nn.Linear(channels, self.E)
        self.experts = nn.ModuleList([
            nn.Sequential(
                KANLinear(channels, expert_hidden, grid_size, spline_order),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                KANLinear(expert_hidden, channels, grid_size, spline_order),
            )
            for _ in range(self.E)
        ])
        self.K_head = KANLinear(channels, 2, grid_size, spline_order)

    def forward(self, F: Tensor, S: Tensor) -> dict[str, Tensor]:
        """Return z_met, p_met and the unweighted balancing loss L_bal."""
        S_aligned = functional.interpolate(
            S, size=F.shape[2:], mode="trilinear", align_corners=False
        )
        Z = torch.cat((F, S_aligned), dim=1)  # Equation (4).
        B, channels, D, H, W = Z.shape
        g_d, g_h, g_w = self.grid
        if D % g_d or H % g_h or W % g_w:
            raise ValueError("Feature dimensions must support a 4 x 4 x 4 grid.")
        blocks = Z.reshape(
            B, channels, g_d, D // g_d, g_h, H // g_h, g_w, W // g_w
        ).permute(0, 2, 4, 6, 1, 3, 5, 7)
        x_b = blocks.mean(dim=(-3, -2, -1)).reshape(B * self.P, channels)
        x_bar_b = self.LN_r(x_b)  # Equation (5) and LN_r in equation (6).
        r_b = self.router(x_bar_b) / self.tau
        selected_scores, T_b = r_b.topk(self.k, dim=-1)
        g_be = selected_scores.softmax(dim=-1)  # Equation (6).

        M = x_b.shape[0]
        capacity = math.floor(1.25 * M * self.k / self.E) + 1
        u_b = torch.zeros_like(x_bar_b)
        accepted_counts = r_b.new_zeros(self.E)
        for e, expert in enumerate(self.experts):
            rows, slots = torch.where(T_b == e)
            rows, slots = rows[:capacity], slots[:capacity]
            if rows.numel():
                # Equation (7), sum only over accepted assignments A_b.
                contribution = g_be[rows, slots, None] * expert(x_bar_b[rows])
                u_b = u_b.index_add(0, rows, contribution)
                accepted_counts[e] = rows.numel()
        h_b = self.K_head(self.LN_h(u_b)).reshape(B, self.P, 2)
        c_b = r_b.max(dim=-1).values.reshape(B, self.P)
        alpha_b = c_b.softmax(dim=1)
        z_met = (alpha_b[..., None] * h_b).sum(dim=1)  # Equation (9).
        p_met = z_met.softmax(dim=-1)

        pi_e = r_b.softmax(dim=-1).mean(dim=0)
        f_e = accepted_counts / accepted_counts.sum()
        L_bal = self.E * (pi_e * f_e).sum()  # Equation (10).
        return {"z_met": z_met, "p_met": p_met, "L_bal": L_bal}
