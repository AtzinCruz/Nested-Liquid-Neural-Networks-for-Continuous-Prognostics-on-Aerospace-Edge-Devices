"""
Plain CfC baseline.

Same CfC dynamics as the Nested LNN core, but without the NCP sparse wiring
and without the Level-0/Level-1 split. Serves as ablation: any improvement
of Nested LNN over this baseline isolates the contribution of the structural
parameter decoupling, not the CfC dynamics themselves.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .cfc_cell import CfCCell


class CfCBaseline(nn.Module):
    def __init__(
        self,
        input_size: int = 17,
        hidden_size: int = 48,
        tau_min: float = 0.01,
        tau_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.cfc = CfCCell(hidden_size, hidden_size, tau_min=tau_min, tau_max=tau_max)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.hidden_size = hidden_size

    def forward(self, seq: torch.Tensor, delta_t: float = 1.0) -> torch.Tensor:
        B, T, _ = seq.shape
        h = seq.new_zeros(B, self.hidden_size)
        for t in range(T):
            x_t = self.input_proj(seq[:, t, :])
            h = self.cfc(x_t, h, delta_t=delta_t)
        return self.head(h).squeeze(-1)
