"""
dataset.py
----------
RNA sequence encoding and PyTorch DataLoader creation.
Implements process_dataframe_fast() and split_X_Y() from the notebooks.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader


def process_dataframe_fast(df: pd.DataFrame, max_len: int = 457) -> list:
    """
    Encode RNA sequences into numpy tensors of shape (max_len, 6):
      - Columns 0-3 : One-Hot encoding {A->0, C->1, G->2, U->3}
      - Column  4   : DMS reactivity (robust z-score normalized)
      - Column  5   : 2A3 reactivity (robust z-score normalized)

    Normalization parameters (median + MAD) are computed globally across
    all sequences in the input DataFrame.
    Unprobed positions (NaN) are set to 0 via nan_to_num.

    Args:
        df:      DataFrame with columns 'sequence', 'experiment_type',
                 and 'reactivity_XXXX' columns.
        max_len: Padding length (default 457, max length in the test set).

    Returns:
        List of numpy arrays of shape (max_len, 6).
    """
    mapping = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    factor  = 1.4826

    # 1. Index by (sequence, experiment_type) for fast lookup
    grouped  = df.groupby(['sequence', 'experiment_type'])
    dms_dict = {}
    a3_dict  = {}

    for (seq, exp), subdf in grouped:
        row    = subdf.iloc[0]
        values = [row[f'reactivity_{i + 1:04d}'] for i in range(len(seq))]
        if exp == 'DMS_MaP':
            dms_dict[seq] = np.array(values)
        elif exp == '2A3_MaP':
            a3_dict[seq] = np.array(values)

    unique_sequences = df['sequence'].unique()

    # 2. Compute global robust normalization parameters
    dms_values = np.concatenate([v[~np.isnan(v)] for v in dms_dict.values()])
    a3_values  = np.concatenate([v[~np.isnan(v)] for v in a3_dict.values()])

    dms_median = np.nanmedian(dms_values)
    dms_mad    = np.nanmedian(np.abs(dms_values - dms_median))
    a3_median  = np.nanmedian(a3_values)
    a3_mad     = np.nanmedian(np.abs(a3_values - a3_median))

    print(f"[INFO] DMS  median={dms_median:.3f}, MAD={dms_mad:.3f}")
    print(f"[INFO] 2A3  median={a3_median:.3f},  MAD={a3_mad:.3f}")

    # 3. Build one tensor per sequence
    result_list = []
    for seq in unique_sequences:
        seq_len = len(seq)
        tensor  = np.zeros((max_len, 6), dtype=np.float32)

        # One-Hot encoding
        for i, nuc in enumerate(seq):
            if i >= max_len:
                break
            if nuc in mapping:
                tensor[i, mapping[nuc]] = 1

        # Normalized reactivities (NaN -> 0)
        dms_vals = dms_dict.get(seq, np.full(seq_len, np.nan))
        a3_vals  = a3_dict.get(seq,  np.full(seq_len, np.nan))

        if len(dms_vals) > 0:
            dms_norm = np.nan_to_num(
                (dms_vals - dms_median) / (factor * dms_mad)
            )
            tensor[:min(seq_len, max_len), 4] = dms_norm[:max_len]

        if len(a3_vals) > 0:
            a3_norm = np.nan_to_num(
                (a3_vals - a3_median) / (factor * a3_mad)
            )
            tensor[:min(seq_len, max_len), 5] = a3_norm[:max_len]

        result_list.append(tensor)

    return result_list


def split_X_Y(tensor_list: list):
    """
    Split X (one-hot features) and Y (reactivities) from the tensor list.

    Args:
        tensor_list: List of arrays of shape (max_len, 6).

    Returns:
        X: np.ndarray of shape (n_samples, max_len, 4)
        Y: np.ndarray of shape (n_samples, max_len, 2)
    """
    X = np.stack([t[:, :4] for t in tensor_list])  # one-hot columns
    Y = np.stack([t[:, 4:] for t in tensor_list])  # reactivity columns
    return X, Y


def create_mask(y: torch.Tensor) -> torch.Tensor:
    """Binary float mask: 1 where y != 0 (valid position), 0 for padding/NaN."""
    return (y != 0).float()


def make_dataloaders(X_train, Y_train, X_val, Y_val, X_test, Y_test,
                     batch_size: int = 128,
                     device: torch.device = None):
    """
    Convert numpy arrays to TensorDatasets and return DataLoaders.

    Args:
        X_train, Y_train, X_val, Y_val, X_test, Y_test: Numpy arrays.
        batch_size: Batch size (default 128).
        device:     Target PyTorch device. Defaults to CPU.

    Returns:
        train_loader, val_loader, test_loader
    """
    if device is None:
        device = torch.device('cpu')

    def to_tensor(arr):
        return torch.tensor(arr, dtype=torch.float32).to(device)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), to_tensor(Y_train)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(to_tensor(X_val), to_tensor(Y_val)),
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(to_tensor(X_test), to_tensor(Y_test)),
        batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader