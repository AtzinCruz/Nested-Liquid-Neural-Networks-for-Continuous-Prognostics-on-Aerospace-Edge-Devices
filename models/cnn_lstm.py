"""
CNN-LSTM hybrid baseline.

1-D convolution along the time axis extracts local degradation patterns from
the sliding window; the LSTM then models long-range dependencies on the
convolved representation. Standard state-of-the-art configuration for
multivariate sensor time series in PHM.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNLSTMBaseline(nn.Module):
    def __init__(
        self,
        input_size: int = 17,
        cnn_channels: int = 32,
        kernel_size: int = 3,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        # nn.Conv1d expects (B, C_in, T). We treat features as channels.
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, cnn_channels, kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size, padding=padding),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, T, F) -> (B,)."""
        # (B, T, F) -> (B, F, T) for Conv1d
        x = seq.transpose(1, 2)
        x = self.conv(x)
        # back to (B, T, C) for LSTM
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)
