"""
metrics.py
----------
Masked metrics for PyTorch and TensorFlow/Keras.
The mask is based on y != 0 (valid positions only).
"""

import torch
import numpy as np


# ── PyTorch ───────────────────────────────────────────────────────────────────

def create_mask(y: torch.Tensor) -> torch.Tensor:
    """Float mask: 1 where y != 0, 0 otherwise."""
    return (y != 0).float()


def masked_mse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    mask = create_mask(y_true)
    return ((y_pred - y_true) ** 2 * mask).sum() / mask.sum()


def masked_mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    mask = create_mask(y_true)
    return (torch.abs(y_pred - y_true) * mask).sum() / mask.sum()


def masked_rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(masked_mse(y_pred, y_true))


def compute_test_metrics(y_pred: torch.Tensor,
                         y_true: torch.Tensor) -> dict:
    """
    Compute MSE, MAE and RMSE on the test set after masking.

    Returns:
        dict with keys 'mse', 'mae', 'rmse'.
    """
    mask          = create_mask(y_true).bool()
    y_pred_masked = y_pred[mask]
    y_true_masked = y_true[mask]

    mse  = torch.mean((y_pred_masked - y_true_masked) ** 2).item()
    mae  = torch.mean(torch.abs(y_pred_masked - y_true_masked)).item()
    rmse = np.sqrt(mse)

    print(f"Test MSE  : {mse:.4f}")
    print(f"Test MAE  : {mae:.4f}")
    print(f"Test RMSE : {rmse:.4f}")
    return {'mse': mse, 'mae': mae, 'rmse': rmse}


# ── TensorFlow / Keras ────────────────────────────────────────────────────────

def tf_masked_mse(y_true, y_pred):
    """Masked MSE for Keras (loss and metric)."""
    import tensorflow as tf
    mask = tf.cast(
        tf.reduce_any(tf.not_equal(y_true, 0), axis=2, keepdims=True),
        tf.float32
    )
    return tf.reduce_sum((y_true - y_pred) ** 2 * mask) / tf.reduce_sum(mask)


def tf_masked_mae(y_true, y_pred):
    """Masked MAE for Keras."""
    import tensorflow as tf
    mask = tf.cast(
        tf.reduce_any(tf.not_equal(y_true, 0), axis=2, keepdims=True),
        tf.float32
    )
    return tf.reduce_sum(tf.abs(y_true - y_pred) * mask) / tf.reduce_sum(mask)


def tf_masked_rmse(y_true, y_pred):
    """Masked RMSE for Keras."""
    import tensorflow as tf
    return tf.sqrt(tf_masked_mse(y_true, y_pred))