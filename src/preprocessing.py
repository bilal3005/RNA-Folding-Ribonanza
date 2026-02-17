"""
preprocessing.py
----------------
Dataset quality filtering and train/val/test split on unique sequences.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def filter_dataset(df: pd.DataFrame,
                   reads_threshold: int = 100,
                   snr_threshold: float = 1.0) -> pd.DataFrame:
    """
    Filter low-quality observations and remove replicates.

    Steps:
      1. Keep SN_filter == 1 (SNR > snr_threshold and reads > reads_threshold).
      2. Deduplicate: for each (sequence, experiment_type), keep the highest SNR.
      3. Keep only sequences that have both DMS and 2A3 measurements.

    Args:
        df:                Raw training DataFrame (train_data.csv).
        reads_threshold:   Minimum number of reads (default 100).
        snr_threshold:     Minimum signal-to-noise ratio (default 1.0).

    Returns:
        Filtered and shuffled DataFrame.
    """
    # Step 1: SN_filter
    df_filtered = df[df['SN_filter'] == 1].copy()
    df_filtered = df_filtered[
        (df_filtered['reads'] >= reads_threshold) &
        (df_filtered['signal_to_noise'] >= snr_threshold)
    ]
    print(f"After SN_filter=1 : {len(df_filtered)} "
          f"({len(df_filtered) / len(df) * 100:.1f}%)")

    # Step 2: deduplication — keep highest SNR per (sequence, experiment_type)
    df_unique = (
        df_filtered
        .sort_values('signal_to_noise', ascending=False)
        .drop_duplicates(subset=['sequence', 'experiment_type'])
    )
    print(f"After deduplication : {len(df_unique)} "
          f"({len(df_unique) / len(df) * 100:.1f}%)")

    # Step 3: keep only sequences with both DMS + 2A3
    seq_counts = df_unique.groupby('sequence')['experiment_type'].nunique()
    valid_sequences = seq_counts[seq_counts == 2].index
    df_final = df_unique[df_unique['sequence'].isin(valid_sequences)].copy()
    print(f"After DMS+2A3 filter : {len(df_final)} "
          f"({len(df_final) / len(df) * 100:.1f}%) "
          f"— {df_final['sequence'].nunique()} unique sequences")

    return df_final.sample(frac=1, random_state=42).reset_index(drop=True)


def remove_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns not used during training."""
    cols_to_remove = ["sequence_id", "dataset_name", "reads", "SN_filter"]
    error_cols = [c for c in df.columns if "reactivity_error" in c]
    cols_to_remove.extend(error_cols)
    return df.drop(columns=[c for c in cols_to_remove if c in df.columns])


def split_by_sequence(df: pd.DataFrame,
                      test_size: float = 0.30,
                      val_ratio: float = 0.40,
                      random_state: int = 42):
    """
    Train/val/test split on unique sequences to prevent data leakage.
    Approximate result: 70% train / 18% val / 12% test.

    Args:
        df:            Filtered DataFrame.
        test_size:     Fraction of sequences held out for val+test (default 0.30).
        val_ratio:     Among val+test sequences, fraction kept for val (default 0.40).
        random_state:  Reproducibility seed.

    Returns:
        df_train, df_val, df_test
    """
    unique_seqs = df['sequence'].unique()
    train_seqs, temp_seqs = train_test_split(
        unique_seqs, test_size=test_size, random_state=random_state
    )
    val_seqs, test_seqs = train_test_split(
        temp_seqs, test_size=val_ratio, random_state=random_state
    )

    df_train = df[df['sequence'].isin(train_seqs)].copy()
    df_val   = df[df['sequence'].isin(val_seqs)].copy()
    df_test  = df[df['sequence'].isin(test_seqs)].copy()

    n = len(df)
    print(f"Train : {len(df_train)} ({len(df_train) / n * 100:.1f}%)")
    print(f"Val   : {len(df_val)}   ({len(df_val)   / n * 100:.1f}%)")
    print(f"Test  : {len(df_test)}  ({len(df_test)  / n * 100:.1f}%)")

    return df_train, df_val, df_test