"""
Nested Liquid Neural Network with Level-0 / Level-1 parameter split.

Architecture:
    Sensory(17)  -- NCP -->  Inter(32)  -- CfC -->  Command(16)  -- NCP -->  Motor(1)

Parameter levels (the structural guarantee against catastrophic forgetting):

    Level-0  : All synaptic weights (NCP projections, CfC W_f, W_gate, W_tau).
               Update rate f0 -> 0 during Phase 2.
               Mapped to Flash on the MCU (read-only during flight).

    Level-1  : The adaptive tau-correction (tau_scale, tau_delta) that
               re-weights inputs to the CfC cell during online adaptation,
               plus the bounded read-out head -- the 51-value SRAM set the
               deployed firmware adapts.
               Update rate f1 > 0 during Phase 2.
               Mapped to SRAM on the MCU (read/write).

Online update (Phase 2) uses Delta Gradient Descent on Level-1:

    delta_theta_t = -alpha * (g_t + gamma * (theta_t - theta_{t-1}))

with gamma a momentum-like coefficient. We implement DGD as an explicit
optimiser below rather than reusing torch.optim.SGD with momentum to keep
the update rule visible to the reader.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from .cfc_cell import CfCCell
from .ncp_wiring import NCPWiring


class NestedLNN(nn.Module):
    def __init__(
        self,
        input_size: int = 17,
        inter_size: int = 32,
        command_size: int = 16,
        output_size: int = 1,
        sparsity: float = 0.5,
        tau_min: float = 0.01,
        tau_max: float = 10.0,
        level1_head: bool = True,
        output_scale: float = 125.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.inter_size = inter_size
        self.command_size = command_size
        self.output_size = output_size
        # When False, the model reverts to the original tau-only Level-1
        # pathway (paper's pre-redesign configuration) for ablation.
        self.use_level1_head = level1_head

        # --- Level-0 spatial projections + CfC backbone ----------------
        self.sensory_to_inter = NCPWiring(
            input_size, inter_size, sparsity=sparsity, seed=1
        )
        self.cfc = CfCCell(inter_size, command_size, tau_min=tau_min, tau_max=tau_max)
        self.command_to_motor = NCPWiring(
            command_size, output_size, sparsity=sparsity, seed=2
        )
        # Constant output scale (= the RUL clip, in cycles). The CfC hidden
        # state is bounded to (-1, 1), so an unscaled sparse motor read-out
        # must grow weights of magnitude ~RUL_CLIP/|h| to span the label range
        # while Adam's weight decay pulls them back -- a conditioning artifact
        # that costs ~4x test RMSE. Scaling the Level-0 output by the RUL clip
        # keeps the motor weights at O(1). Not trained; adds no parameters.
        self.register_buffer("output_scale", torch.tensor(float(output_scale)))

        # --- Level-1 adaptive scaling ----------------------------------
        # A small learnable vector that re-weights inputs during in-flight
        # adaptation. tau_corr = 1 + tau_scale * tanh(tau_delta); this is
        # multiplicative around 1 so it perturbs the CfC dynamics without
        # destabilising them when initialised at zero.
        self.tau_scale = nn.Parameter(torch.tensor(0.1), requires_grad=True)
        self.tau_delta = nn.Parameter(torch.zeros(inter_size), requires_grad=True)

        # --- Level-1 read-out head (SRAM-resident) ---------------------
        # The plasticity audit (paper Sec. 4.7) showed the tau-only pathway
        # has negligible output authority: a frozen CfC backbone + frozen NCP
        # read-out damp any *input* perturbation to ~0. We therefore add a
        # small Level-1 head that reads the final hidden state directly and
        # produces a residual RUL correction *after* the frozen backbone,
        # giving the adaptable pathway genuine, undamped output authority.
        #
        # A scalar gate initialised at exactly 0 makes the head's contribution
        # vanish at initialisation, so the pre-adaptation output equals the
        # Level-0 output and BWT = 0 still holds structurally at init -- the
        # head only acquires authority through Phase-2 anomaly gradients.
        # The head weights are initialised small-but-nonzero while the gate is
        # exactly 0. This keeps the init output identical to Level-0 (gate*head
        # = 0) yet leaves d(loss)/d(gate) proportional to head(h) != 0, so the
        # gate receives gradient and the pathway is not stuck at the origin
        # (the symmetric all-zero init would have zero gradient on both gate and
        # head, freezing plasticity). Only the gate must be zero for the BWT=0
        # init guarantee; the head weights need not be.
        if self.use_level1_head:
            self.level1_head = nn.Linear(command_size, output_size)
            nn.init.normal_(self.level1_head.weight, std=0.1)
            nn.init.zeros_(self.level1_head.bias)
            self.head_gate = nn.Parameter(torch.zeros(1), requires_grad=True)
            # Fixed range (in RUL cycles) of the bounded head correction. Not
            # trained; sets how much online authority the Level-1 head may
            # exert. 40 cycles is a third of the 125-cycle RUL clip.
            self.register_buffer("head_scale", torch.tensor(40.0))

    # ------------------------------------------------------------------
    # Level partitioning
    # ------------------------------------------------------------------
    def level0_parameters(self) -> Iterable[nn.Parameter]:
        """The frozen certified base (Flash-resident): every parameter of the
        clean-pathway forward map, including all three CfC kernels
        (W_f, W_gate, W_tau)."""
        for p in self.sensory_to_inter.parameters():
            yield p
        for p in self.cfc.parameters():
            yield p
        for p in self.command_to_motor.parameters():
            yield p

    def level1_parameters(self) -> Iterable[nn.Parameter]:
        """The in-flight adaptable set (SRAM-resident): tau_scale, tau_delta,
        and the read-out head -- the 51-value set the deployed firmware adapts.

        The CfC W_tau projection is deliberately NOT Level-1: it feeds the
        clean (adapt_tau=False) pathway too, so adapting it would let anomaly
        gradients drift the certified clean-task output (measured at up to
        ~1.5 cycles clean-RMSE shift at mild anomaly severity). Keeping it
        frozen makes the clean pathway bit-identical across any Phase-2
        trajectory, which is the structural BWT=0 guarantee.
        """
        yield self.tau_scale
        yield self.tau_delta
        # Level-1 read-out head + its scalar gate (SRAM-resident).
        if self.use_level1_head:
            for p in self.level1_head.parameters():
                yield p
            yield self.head_gate

    def freeze_level0(self) -> None:
        for p in self.level0_parameters():
            p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        seq: torch.Tensor,
        adapt_tau: bool = False,
        delta_t: float = 1.0,
    ) -> torch.Tensor:
        """seq: (B, T, input_size). Returns (B,) RUL estimate."""
        B, T, _ = seq.shape
        h = seq.new_zeros(B, self.command_size)

        for t in range(T):
            x_t = self.sensory_to_inter(seq[:, t, :])
            if adapt_tau:
                tau_corr = 1.0 + self.tau_scale * torch.tanh(self.tau_delta)
                x_t = x_t * tau_corr
            h = self.cfc(x_t, h, delta_t=delta_t)

        out = self.output_scale * self.command_to_motor(h).squeeze(-1)

        if adapt_tau and self.use_level1_head:
            # Level-1 residual read-out: a small SRAM-resident correction read
            # directly from the final hidden state, gated so it is exactly 0 at
            # initialisation. This is what gives the adaptable pathway real
            # output authority (see plasticity audit). The Level-0 term `out`
            # above is unchanged, so the frozen base pathway is preserved.
            # tanh on the head output bounds the per-sample correction to
            # +/- head_scale cycles, keeping the residual stable under the
            # higher Level-1 learning rate the head needs (an unbounded
            # gate*linear product diverges to NaN at lr >= 5e-3). The gate
            # still starts at 0 so the init output is unchanged.
            correction = (self.head_gate
                          * torch.tanh(self.level1_head(h))).squeeze(-1)
            out = out + self.head_scale * correction

        return out


class DeltaGradientDescent(torch.optim.Optimizer):
    """Delta Gradient Descent for Level-1 online updates.

        delta_theta_t = -alpha * (g_t + gamma * (theta_t - theta_{t-1}))

    gamma acts like momentum on the *parameter increment*, dampening
    oscillations of tau under noisy in-flight gradients.
    """

    def __init__(self, params, lr: float = 5e-4, gamma: float = 0.1):
        if lr <= 0:
            raise ValueError(f"Invalid lr={lr}")
        if gamma < 0:
            raise ValueError(f"Invalid gamma={gamma}")
        defaults = dict(lr=lr, gamma=gamma)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            gamma = group["gamma"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "prev_param" not in state:
                    state["prev_param"] = p.detach().clone()

                delta_param = p.detach() - state["prev_param"]
                update = -lr * (p.grad + gamma * delta_param)
                state["prev_param"] = p.detach().clone()
                p.add_(update)
        return loss
