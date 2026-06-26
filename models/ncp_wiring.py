"""
Neural Circuit Policy (NCP) sparse topology.

Reference: Lechner et al., Nature Machine Intelligence 2(10), 642-652 (2020).

Hierarchy:

    Sensory  --->  Inter-neurons  --->  Command  --->  Motor (RUL)

A binary sparsity mask (50 % zeros by default) is applied to inter-layer
weight matrices. The mask is fixed at construction time and registered as a
non-trainable buffer; gradients through masked weights are zero, so the
sparse structure is preserved across training.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NCPWiring(nn.Module):
    """Sparse linear projection emulating biological micro-connectivity.

    out = (W * mask) @ x + b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        sparsity: float = 0.5,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sparsity = sparsity

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

        # Fixed sparsity mask. Guarantee each row has at least one connection.
        g = torch.Generator().manual_seed(seed)
        mask = (torch.rand(out_features, in_features, generator=g) > sparsity).float()
        for r in range(out_features):
            if mask[r].sum() == 0:
                col = torch.randint(0, in_features, (1,), generator=g).item()
                mask[r, col] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight * self.mask, self.bias)

    def active_param_count(self) -> int:
        return int(self.mask.sum().item()) + self.out_features  # +bias
