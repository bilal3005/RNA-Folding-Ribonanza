"""
bilstm.py
---------
BiLSTMOptim: stacked bidirectional LSTM with residual connection.

Architecture:
    Input  (B, 457, 4)
    → BiLSTM(128, bidirectional=True) → LayerNorm(256) → Dropout(0.3)
    → BiLSTM(64,  bidirectional=True) → LayerNorm(128) → Dropout(0.3)
    → Residual: Linear(256 → 128) applied to first-layer output
    → Linear(128 → 2)
    Output (B, 457, 2)
"""

import torch
import torch.nn as nn


class BiLSTMOptim(nn.Module):
    """
    Stacked bidirectional LSTM with residual connection.

    Args:
        input_size:  Input feature dimension (4 for one-hot encoding).
        hidden1:     Units in the first BiLSTM layer (output = hidden1 * 2).
        hidden2:     Units in the second BiLSTM layer (output = hidden2 * 2).
        output_size: Number of targets per position (2: DMS + 2A3).
        dropout:     Dropout rate (default 0.3).
    """

    def __init__(self,
                 input_size: int = 4,
                 hidden1: int = 128,
                 hidden2: int = 64,
                 output_size: int = 2,
                 dropout: float = 0.3):
        super(BiLSTMOptim, self).__init__()

        self.lstm1 = nn.LSTM(input_size, hidden1,
                             batch_first=True, bidirectional=True)
        self.norm1 = nn.LayerNorm(hidden1 * 2)
        self.drop1 = nn.Dropout(dropout)

        self.lstm2 = nn.LSTM(hidden1 * 2, hidden2,
                             batch_first=True, bidirectional=True)
        self.norm2 = nn.LayerNorm(hidden2 * 2)
        self.drop2 = nn.Dropout(dropout)

        # Residual projection: hidden1*2 → hidden2*2
        self.residual_fc = nn.Linear(hidden1 * 2, hidden2 * 2)

        self.fc = nn.Linear(hidden2 * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:   (batch, seq_len, 4)
        Returns:
            out: (batch, seq_len, 2)
        """
        out, _ = self.lstm1(x)              # (B, L, 256)
        out    = self.norm1(out)
        out    = self.drop1(out)

        out2, _ = self.lstm2(out)           # (B, L, 128)
        out2    = self.norm2(out2)
        out2    = self.drop2(out2)

        out2 = out2 + self.residual_fc(out) # residual connection

        return self.fc(out2)                # (B, L, 2)