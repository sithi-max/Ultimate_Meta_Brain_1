from __future__ import annotations

"""
Offline Transformer research module.
Not wired to live trading; used for experimentation only.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import json

import numpy as np
import pandas as pd

from lgbm_utils import sanitize_lgbm_params
try:  # Optional dependency
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - torch may not be installed
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional
    LGBMClassifier = None

BASE_DIR = Path(__file__).resolve().parent
TRANSFORMER_PATH = BASE_DIR / "eurusd_transformer.pt"
TRANSFORMER_CONFIG = BASE_DIR / "eurusd_transformer_config.json"


def _build_sequences(df: pd.DataFrame, feature_cols: List[str], seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    X_list = []
    y_list = []
    values = df[feature_cols].values
    targets = df["y"].values if "y" in df.columns else (df["close"].shift(-1) > df["close"]).astype(int).values
    for i in range(seq_len, len(df) - 1):
        X_list.append(values[i - seq_len : i])
        y_list.append(targets[i])
    X = np.stack(X_list).astype("float32")
    y = np.asarray(y_list).astype("int64")
    return X, y


class TransformerClassifier(nn.Module):
    def __init__(self, feature_dim: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        enc = self.encoder(x)
        pooled = enc[:, -1, :]
        logits = self.head(pooled)
        return logits.squeeze(-1)


def _prepare_dataloader(csv_path: Path, feature_cols: List[str], seq_len: int, batch_size: int = 64) -> DataLoader:
    df = pd.read_csv(csv_path, parse_dates=["time"])
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    X, y = _build_sequences(df, feature_cols, seq_len)
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)


def train_transformer_offline(
    csv_path: Path,
    feature_cols: List[str],
    seq_len: int = 32,
    epochs: int = 3,
    lr: float = 1e-3,
) -> Dict:
    if torch is None:
        raise ImportError("PyTorch is required for transformer training.")

    loader = _prepare_dataloader(csv_path, feature_cols, seq_len)
    model = TransformerClassifier(feature_dim=len(feature_cols))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"[Transformer] epoch {epoch+1}/{epochs} loss={total_loss/len(loader):.4f}")

    TRANSFORMER_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), TRANSFORMER_PATH)
    cfg = {"seq_len": seq_len, "feature_dim": len(feature_cols), "feature_cols": feature_cols}
    TRANSFORMER_CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def evaluate_baseline_vs_transformer(csv_path: Path, feature_cols: List[str], seq_len: int = 32) -> Dict[str, float]:
    """Quick AUC comparison between transformer and LightGBM baseline."""
    results: Dict[str, float] = {}
    df = pd.read_csv(csv_path, parse_dates=["time"])
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    if LGBMClassifier:
        split = int(len(df) * 0.8)
        train_df, test_df = df.iloc[:split], df.iloc[split:]
        X_train, y_train = train_df[feature_cols], train_df["y"]
        X_test, y_test = test_df[feature_cols], test_df["y"]
        params = sanitize_lgbm_params(
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
            }
        )
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        from sklearn.metrics import roc_auc_score

        results["lgb_auc"] = float(roc_auc_score(y_test, prob))

    if torch:
        X, y = _build_sequences(df, feature_cols, seq_len)
        split = int(len(X) * 0.8)
        X_train, y_train = X[:split], y[:split]
        X_test, y_test = X[split:], y[split:]
        model = TransformerClassifier(feature_dim=len(feature_cols))
        # Random init evaluation only; training handled elsewhere
        with torch.no_grad():
            logits = model(torch.tensor(X_test, dtype=torch.float32))
            prob = torch.sigmoid(logits).numpy()
            from sklearn.metrics import roc_auc_score

            results["transformer_auc"] = float(roc_auc_score(y_test, prob))
    return results


if __name__ == "__main__":
    import json

    feature_cols_demo = ["ret_1", "ret_3", "ret_5", "atr_14", "rolling_range_10", "ema_10", "ema_20", "rsi_14"]
    try:
        cfg = train_transformer_offline(BASE_DIR.parent / "data" / "history" / "EURUSD" / "EURUSD_M1_dataset_v2.csv", feature_cols_demo)
        print("Saved transformer config:", cfg)
    except Exception as exc:  # pragma: no cover - defensive
        print("Transformer training skipped:", exc)
