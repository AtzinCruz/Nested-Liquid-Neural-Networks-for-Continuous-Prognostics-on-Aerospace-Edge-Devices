"""
Liquid Time-Constant (LTC) cell.

Implements the discretised LTC state update (Hasani et al., 2021):

    dx/dt = -x(t) / tau(x, I, theta)  +  f(x, I, t, theta)

with the closed-form-style discretisation used as a fast surrogate:

    tau   = tau_min + softplus(W_tau [x; I] + b_tau)
    f     = tanh   (W_f   [x; I])
    g     = sigmoid(W_gate[x; I])
    decay = exp(-dt / tau)
    h_new = decay * h + (1 - decay) * f * g

Control-theory view: each neuron is a first-order leaky integrator whose
time constant tau is state- and input-dependent. This makes LTC neurons act
as adaptive low-pass filters along sensor trajectories.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LTCCell(nn.Module):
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

        # Bias init so initial tau ~ tau_min + softplus(1) ~ 1.3 (well inside range).
        nn.init.constant_(self.W_tau.bias, 1.0)

    def forward(
        self,
        x_t: torch.Tensor,
        h: torch.Tensor,
        delta_t: float = 1.0,
    ) -> torch.Tensor:
        """One step.

        x_t : (B, input_size)
        h   : (B, hidden_size)
        """
        xh = torch.cat([x_t, h], dim=-1)
        tau = self.tau_min + F.softplus(self.W_tau(xh))
        tau = torch.clamp(tau, self.tau_min, self.tau_max)
        f = torch.tanh(self.W_f(xh))
        gate = torch.sigmoid(self.W_gate(xh))
        decay = torch.exp(-delta_t / tau)
        return decay * h + (1.0 - decay) * f * gate
