"""
LSTM baseline for C-MAPSS RUL regression.

Standard architecture from the PHM literature, used as the catastrophic-forgetting
foil to the Nested LNN. All weights are updated freely during Phase 2 fine-tuning.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    def __init__(
        self,
        input_size: int = 17,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, T, input_size) -> (B,) RUL estimate."""
        out, _ = self.lstm(seq)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)
