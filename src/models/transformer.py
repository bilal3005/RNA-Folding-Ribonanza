"""
transformer.py
--------------
TransformerModel (PyTorch) and simple LSTM baseline (Keras/TensorFlow).

Transformer architecture:
    Input  (B, 457, 4)
    → TokenAndPositionEmbedding (Linear projection + learned positional nn.Embedding)
    → TransformerBlock × num_blocks (MHA + FFN + LayerNorm + residuals)
    → Dropout → Linear(embed_dim → 2)
    Output (B, 457, 2)

Keras LSTM:
    Input  (457, 4)
    → LSTM(64, return_sequences=True)
    → Dense(2, activation='linear')
"""

import torch
import torch.nn as nn


# ── PyTorch Transformer ───────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Single Transformer block: Multi-Head Self-Attention + FFN + LayerNorm + residuals.

    Args:
        embed_dim: Attention space dimension.
        num_heads: Number of attention heads.
        ff_dim:    Inner feed-forward dimension.
        dropout:   Dropout rate.
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim, num_heads,
                                         dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm1    = nn.LayerNorm(embed_dim)
        self.norm2    = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        attn_output, _ = self.att(x, x, x, key_padding_mask=mask)
        x = self.norm1(x + self.dropout1(attn_output))
        x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


class TokenAndPositionEmbedding(nn.Module):
    """
    Combines a linear projection of input features with a learned positional embedding.

    Args:
        maxlen:      Maximum sequence length.
        feature_dim: Input feature dimension (4 for one-hot).
        embed_dim:   Output embedding dimension.
    """

    def __init__(self, maxlen: int, feature_dim: int = 4, embed_dim: int = 64):
        super().__init__()
        self.token_proj = nn.Linear(feature_dim, embed_dim)
        self.pos_emb    = nn.Embedding(maxlen, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x               = x.float()
        batch_size, seq_len, _ = x.size()
        token_embedding = self.token_proj(x)
        positions       = (
            torch.arange(seq_len, device=x.device)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        return token_embedding + self.pos_emb(positions)


class TransformerModel(nn.Module):
    """
    Transformer for per-position RNA reactivity prediction.

    Args:
        maxlen:     Maximum sequence length (457).
        embed_dim:  Attention dimension (64).
        num_heads:  Number of attention heads (4).
        ff_dim:     Inner FFN dimension (128).
        num_blocks: Number of stacked Transformer blocks (2).
        output_dim: Number of output targets (2).
        dropout:    Dropout rate (0.1).
    """

    def __init__(self,
                 maxlen: int,
                 embed_dim: int = 64,
                 num_heads: int = 4,
                 ff_dim: int = 128,
                 num_blocks: int = 2,
                 output_dim: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.embedding = TokenAndPositionEmbedding(maxlen, 4, embed_dim)
        self.blocks    = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_blocks)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(embed_dim, output_dim)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x:    (batch, seq_len, 4)
            mask: (batch, seq_len) padding mask (optional)
        Returns:
            out: (batch, seq_len, 2)
        """
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x, mask)
        x = self.dropout(x)
        return self.fc(x)


# ── Keras simple LSTM ─────────────────────────────────────────────────────────

def build_simple_lstm(input_shape: tuple = (457, 4),
                      output_size: int = 2,
                      hidden_size: int = 64):
    """
    Build and compile the simple LSTM baseline (TensorFlow/Keras).
    Uses masked metrics from src/metrics.py.

    Args:
        input_shape: Input shape (seq_len, features).
        output_size: Number of outputs per position.
        hidden_size: Number of LSTM units.

    Returns:
        Compiled Keras model.
    """
    try:
        from tensorflow import keras
        from src.metrics import tf_masked_mse, tf_masked_mae, tf_masked_rmse
    except ImportError as e:
        raise ImportError(
            "TensorFlow is required for build_simple_lstm. "
            "Install it with: pip install tensorflow"
        ) from e

    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.LSTM(units=hidden_size, return_sequences=True),
        keras.layers.Dense(units=output_size, activation='linear'),
    ])

    model.compile(
        optimizer='adam',
        loss=tf_masked_mse,
        metrics=[tf_masked_mse, tf_masked_mae, tf_masked_rmse],
    )
    return model