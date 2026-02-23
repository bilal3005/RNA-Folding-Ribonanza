# 🧬 Stanford Ribonanza RNA Folding
### RNA Local Structure Prediction with Deep Learning

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Ribonanza-20BEFF.svg)](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding)

> Author : **Bilal D.**

---

## 📌 Overview

RNA molecules play a critical role beyond simple message carrying, their secondary and tertiary
structures govern catalysis, molecular recognition, and gene regulation. This project builds on
data from the [**Ribonanza RNA Folding**](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding)
Kaggle competition hosted by Stanford University.

The data comes from **MaP-seq chemical mapping experiments**: the reactivity measured at each
position of an RNA sequence (reagents **DMS** and **2A3**) reflects the structural accessibility
of each nucleotide.

**Goal:** predict per-position chemical reactivity profiles directly from the nucleotide sequence, a key step toward *in silico* RNA secondary structure prediction.

---

## 🗂️ Repository Structure

    .
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    └── src/
        ├── preprocessing.py    # Quality filtering and train/val/test split
        ├── dataset.py          # process_dataframe_fast(), split_X_Y(), DataLoaders
        ├── metrics.py          # Masked MSE/MAE/RMSE (PyTorch + TensorFlow)
        ├── visualization.py    # Training curves, pred vs true, heatmaps, scatter
        └── models/
            ├── bilstm.py       # BiLSTMOptim — best performance
            ├── lstmconv.py     # LstmPlusConv — BiLSTM + dilated Conv1D
            └── transformer.py  # TransformerModel (PyTorch) + simple LSTM (Keras)

> **Note:** BiLSTM, LstmPlusConv and Transformer are implemented in **PyTorch**.
> `transformer.py` also contains a simple LSTM baseline in **TensorFlow/Keras**,
> developed as a preliminary exploration.

---

## ⚙️ Pipeline

### 1. Data

| Split | Observations | Unique sequences | Lengths |
|---|---|---|---|
| Raw train | 1,643,680 | 806,578 | 115–206 nt |
| After SN_filter=1 | 437,912 | — | — |
| After deduplication | 335,956 | **167,978** | — |
| Test | — | 1,031,888 | 177–457 nt |

### 2. Filtering

1. Keep `SN_filter == 1` (SNR > 1.0 and reads > 100) → 26.6% of data retained
2. Deduplication: keep highest SNR per `(sequence, experiment_type)` pair
3. Keep only sequences with both DMS **and** 2A3 measurements
4. Split on unique sequences (no data leakage): **70% train / 18% val / 12% test**

### 3. Encoding and Normalization

- **One-Hot encoding**: `{A→0, C→1, G→2, U→3}` → tensor `(max_len=457, 6)` — 4 one-hot columns + 2 reactivity columns
- **Robust normalization**: `(x − median) / (1.4826 × MAD)`, computed globally per reagent
- `nan_to_num` converts unprobed positions (NaN) to 0
- **Mask**: `y != 0` excludes padding and NaN from loss and metric computations

---

## 🧠 Architectures

### BiLSTM

    Input  (B, 457, 4)
    → BiLSTM(128, bidirectional=True) → LayerNorm(256) → Dropout(0.3)
    → BiLSTM(64,  bidirectional=True) → LayerNorm(128) → Dropout(0.3)
    → Residual connection: Linear(256 → 128)
    → Linear(128 → 2)
    Output (B, 457, 2)

### LSTM + Dilated Conv1D

    Input  (B, 457, 4)
    → BiLSTM(64, bidirectional=True)
    → LSTM(32) → Dropout(0.1)
    → Conv1D(32→64,   dilation=1) + ReLU
    → Conv1D(64→128,  dilation=2) + ReLU
    → Conv1D(128→256, dilation=4) + ReLU
    → Linear(256 → 2)
    Output (B, 457, 2)

### Transformer

    Input  (B, 457, 4)
    → TokenAndPositionEmbedding (Linear projection + learned positional nn.Embedding)
    → TransformerBlock × 2 (MultiHeadAttention 4 heads + FFN + LayerNorm + residuals)
    → Dropout(0.1) → Linear(64 → 2)
    Output (B, 457, 2)

### Simple LSTM — Keras

    Input  (457, 4)
    → LSTM(64, return_sequences=True)
    → Dense(2, activation='linear')

---

## 📊 Results

| Model | Framework | MAE (test) | MSE (test) |
|---|---|---|---|
| Simple LSTM | TensorFlow/Keras | 2.47 | 8.94 |
| **BiLSTM** | **PyTorch** | **1.07** | **3.49** |
| LSTM + Conv1D | PyTorch | 1.10 | 3.68 |
| Transformer | PyTorch | 1.20 | 4.34 |

Metrics computed on valid positions only (mask `y != 0`), predictions clipped to [0, 1].

**Key findings:**
- **BiLSTM** achieves the best performance thanks to bidirectional context at each nucleotide position.
- **LSTM + Conv1D** is the best trade-off between performance and compute cost.
- **Transformer** has the highest potential on larger datasets but is more sensitive to overfitting at this data scale.

---

## 🚀 Installation & Usage

### Setup

```bash
git clone https://github.com//RNA-Folding-Ribonanza.git
cd RNA-Folding-Ribonanza
pip install -r requirements.txt
```

### Get the Data

Download from [Kaggle](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/data) (~10 GB) and place in `data/`.

### Running the Code

**Step 1 — Preprocess**

```python
from src.preprocessing import filter_dataset, split_by_sequence
import pandas as pd

df = filter_dataset(pd.read_csv('data/train_data.csv'))
df_train, df_val, df_test = split_by_sequence(df)
# Save to CSV for later use
```

**Step 2 — Encode & Load**

```python
from src.dataset import process_dataframe_fast, split_X_Y, make_dataloaders

tensors = process_dataframe_fast(df_train)
X, Y = split_X_Y(tensors)
train_loader, val_loader, test_loader = make_dataloaders(...)
```

**Step 3 — Train**

```python
from src.models.bilstm import BiLSTMOptim
from src.metrics import masked_mse

model = BiLSTMOptim().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(40):
    for x, y in train_loader:
        loss = masked_mse(model(x), y)
        loss.backward()
        optimizer.step()
```

**Step 4 — Evaluate**

```python
from src.metrics import compute_test_metrics
from src.visualization import plot_pred_vs_true

y_pred = torch.cat([model(x) for x, _ in test_loader])
compute_test_metrics(y_pred, y_true)  # MSE, MAE, RMSE
plot_pred_vs_true(y_true, y_pred)
```

### Try Other Models

```python
from src.models.lstmconv import LstmPlusConv        # LSTM + Conv1D
from src.models.transformer import TransformerModel # Transformer
from src.models.transformer import build_simple_lstm # Keras baseline

---

## 📚 References

1. Vicens & Kieft (2022). *Thoughts on how to think about RNA structure*. PNAS.
2. Bliss et al. (2020). *Predicting RNA SHAPE scores with deep learning*. RNA Biology.
3. Wayment-Steele et al. (2022). *RNA secondary structure packages evaluated by high-throughput experiments*. Nature Methods.
4. Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*. Neural Computation.

---

*Academic project — UPC, Bioinformatics MD, 2025–2026.*
