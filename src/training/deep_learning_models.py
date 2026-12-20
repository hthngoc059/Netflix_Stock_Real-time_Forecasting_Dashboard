from typing import Any, Dict, List

import numpy as np
from pyspark.sql import DataFrame

from src.training.evaluate import evaluate_return_predictions
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _build_sequences(x: np.ndarray, y: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(seq_len - 1, len(x)):
        xs.append(x[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_deep_learning_benchmarks(
    train_df: DataFrame,
    val_df: DataFrame,
    test_df: DataFrame,
    feature_cols: List[str],
    seq_len: int = 10,
    epochs: int = 35,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        logger.info("PyTorch not installed; skipping optional LSTM/GRU benchmarks.")
        return []

    torch.manual_seed(seed)
    np.random.seed(seed)

    def _to_pd(df: DataFrame):
        pdf = df.orderBy("Date").toPandas()
        pdf["Bollinger_Position"] = np.where(
            (pdf["Bollinger_Upper"] - pdf["Bollinger_Lower"]) > 0,
            (pdf["Close"] - pdf["Bollinger_Lower"]) / (pdf["Bollinger_Upper"] - pdf["Bollinger_Lower"]),
            0.5,
        )
        pdf["Bollinger_Width"] = np.where(
            pdf["Bollinger_Middle"] > 0,
            (pdf["Bollinger_Upper"] - pdf["Bollinger_Lower"]) / pdf["Bollinger_Middle"],
            0.0,
        )
        return pdf

    tr_pd = _to_pd(train_df)
    va_pd = _to_pd(val_df)
    te_pd = _to_pd(test_df)

    x_tr_raw = tr_pd[feature_cols].to_numpy(dtype=np.float32)
    mean = x_tr_raw.mean(axis=0, keepdims=True)
    std = np.where(x_tr_raw.std(axis=0, keepdims=True) > 1e-6, x_tr_raw.std(axis=0, keepdims=True), 1.0)

    x_tr = (x_tr_raw - mean) / std
    x_va = (va_pd[feature_cols].to_numpy(dtype=np.float32) - mean) / std
    x_te = (te_pd[feature_cols].to_numpy(dtype=np.float32) - mean) / std

    y_tr = tr_pd["Target_Log_Return"].to_numpy(dtype=np.float32)
    y_va = va_pd["Target_Log_Return"].to_numpy(dtype=np.float32)
    y_te = te_pd["Target_Log_Return"].to_numpy(dtype=np.float32)

    xs_tr, ys_tr = _build_sequences(x_tr, y_tr, seq_len)

    # Prepend tail of train/val so every test row gets a full sequence
    x_te_ctx = np.vstack([x_va[-(seq_len - 1) :], x_te])
    y_te_ctx = np.concatenate([y_va[-(seq_len - 1) :], y_te])
    xs_te, _ = _build_sequences(x_te_ctx, y_te_ctx, seq_len)

    class _RecurrentRegressor(nn.Module):
        def __init__(self, n_features: int, cell_type: str = "LSTM") -> None:
            super().__init__()
            rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
            self.rnn = rnn_cls(n_features, 24, num_layers=1, batch_first=True)
            self.dropout = nn.Dropout(0.2)
            self.head = nn.Linear(24, 1)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(self.dropout(out[:, -1, :])).squeeze(-1)

    results: List[Dict[str, Any]] = []
    for cell_type in ("LSTM", "GRU"):
        model = _RecurrentRegressor(len(feature_cols), cell_type=cell_type)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = nn.MSELoss()

        x_tensor = torch.from_numpy(xs_tr)
        y_tensor = torch.from_numpy(ys_tr)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(x_tensor), y_tensor)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(xs_te)).numpy()

        results.append(
            evaluate_return_predictions(
                te_pd["Close"].to_numpy(),
                te_pd["Target_Next_Close"].to_numpy(),
                y_te,
                preds,
                model_name=f"PyTorch_{cell_type}",
                model_type="deep_learning",
                deployable=False,
            )
        )
    return results
