"""
lstmconv.py
-----------
LstmPlusConv: BiLSTM followed by multi-scale dilated Conv1D layers.

Architecture:
    Input  (B, 457, 4)
    → BiLSTM(64, bidirectional=True)    → (B, 457, 128)
    → LSTM(32)                           → (B, 457, 32)
    → Dropout(0.1)
    → Conv1D(32  → 64,  dilation=1) + ReLU
    → Conv1D(64  → 128, dilation=2) + ReLU
    → Conv1D(128 → 256, dilation=4) + ReLU
    → Linear(256 → 2)
    Output (B, 457, 2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LstmPlusConv(nn.Module):
    """
    BiLSTM combined with dilated Conv1D layers to capture multi-scale
    local sequence patterns.

    Args:
        input_size:  Tuple (seq_len, feature_dim), e.g. (457, 4).
        output_size: Number of targets (2: DMS + 2A3).
        hidden_size: Units in the first BiLSTM layer.
    """

    def __init__(self,
                 input_size: tuple = (457, 4),
                 output_size: int = 2,
                 hidden_size: int = 64):
        super().__init__()

        self.lstm1   = nn.LSTM(input_size[1], hidden_size,
                               batch_first=True, bidirectional=True)
        self.lstm2   = nn.LSTM(hidden_size * 2, 32, batch_first=True)
        self.dropout = nn.Dropout(0.1)

        self.conv1 = nn.Conv1d(32,  64,  kernel_size=3, padding='same')
        self.conv2 = nn.Conv1d(64,  128, kernel_size=3, padding='same', dilation=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding='same', dilation=4)

        self.fc = nn.Linear(256, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:   (batch, seq_len, 4)
        Returns:
            out: (batch, seq_len, 2)
        """
        x, _ = self.lstm1(x)       # (B, L, 128)
        x, _ = self.lstm2(x)       # (B, L, 32)
        x    = self.dropout(x)

        x = x.transpose(1, 2)     # (B, 32, L)  — required by Conv1d
        x = F.relu(self.conv1(x)) # (B, 64,  L)
        x = F.relu(self.conv2(x)) # (B, 128, L)
        x = F.relu(self.conv3(x)) # (B, 256, L)
        x = x.transpose(1, 2)     # (B, L, 256)

        return self.fc(x)          # (B, L, 2)