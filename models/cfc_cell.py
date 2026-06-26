"""
Closed-form Continuous-time (CfC) cell.

Reference: Hasani et al., Nature Machine Intelligence 4(11), 992-1003 (2022).

Bypasses iterative ODE solvers entirely. The hidden state is updated as:

    tau   = tau_min + softplus(W_tau [x; h] + b_tau)
    f     = tanh   (W_f   [x; h])      # candidate state
    g     = sigmoid(W_gate[x; h])      # analytic gate
    h_new = h * exp(-dt / tau) + (1 - exp(-dt / tau)) * f * g

This is one to five orders of magnitude faster than DOPRI5 numerical
integration, which is required for real-time MCU inference.

Note: structurally this matches the LTCCell here; we keep them separate to
make the lineage explicit and to allow each baseline to evolve independently.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CfCCell(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        tau_min: float = 0.01,
        tau_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.tau_min = tau_min
        self.tau_max = tau_max

        total = input_size + hidden_size
        self.W_f = nn.Linear(total, hidden_size)
        self.W_tau = nn.Linear(total, hidden_size)
        self.W_gate = nn.Linear(total, hidden_size)
        nn.init.constant_(self.W_tau.bias, 1.0)

    def forward(
        self,
        x_t: torch.Tensor,
        h: torch.Tensor,
        delta_t: float = 1.0,
    ) -> torch.Tensor:
        xh = torch.cat([x_t, h], dim=-1)
        tau = self.tau_min + F.softplus(self.W_tau(xh))
        tau = torch.clamp(tau, self.tau_min, self.tau_max)
        f = torch.tanh(self.W_f(xh))
        gate = torch.sigmoid(self.W_gate(xh))
        decay = torch.exp(-delta_t / tau)
        return decay * h + (1.0 - decay) * f * gate
