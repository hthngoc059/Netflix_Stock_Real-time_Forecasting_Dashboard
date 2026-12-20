from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def compute_directional_accuracy(
    current_close: np.ndarray,
    next_close: np.ndarray,
    pred_close: np.ndarray,
) -> float:
    actual_dir = np.sign(np.asarray(next_close, dtype=float) - np.asarray(current_close, dtype=float))
    pred_dir = np.sign(np.asarray(pred_close, dtype=float) - np.asarray(current_close, dtype=float))
    if len(actual_dir) == 0:
        return 0.0
    return float(np.mean(actual_dir == pred_dir) * 100.0)


def evaluate_return_predictions(
    current_close: np.ndarray,
    next_close: np.ndarray,
    actual_return: np.ndarray,
    pred_return: np.ndarray,
    model_name: str,
    model_type: str = "spark_mllib",
    deployable: bool = True,
) -> Dict[str, Any]:
    current_close = np.asarray(current_close, dtype=float)
    next_close = np.asarray(next_close, dtype=float)
    actual_return = np.asarray(actual_return, dtype=float)
    pred_return = np.clip(np.asarray(pred_return, dtype=float), -0.5, 0.5)

    pred_close = current_close * np.exp(pred_return)

    ret_metrics = compute_regression_metrics(actual_return, pred_return)
    price_metrics = compute_regression_metrics(next_close, pred_close)
    mape = float(np.mean(np.abs((next_close - pred_close) / np.maximum(next_close, 1e-9))) * 100.0)
    da = compute_directional_accuracy(current_close, next_close, pred_close)

    return {
        "model_name": model_name,
        "model_type": model_type,
        "deployable_spark_pipeline": deployable,
        "n_samples": int(len(next_close)),
        "price_mae": round(price_metrics["mae"], 4),
        "price_mse": round(price_metrics["mse"], 4),
        "price_rmse": round(price_metrics["rmse"], 4),
        "price_mape": round(mape, 4),
        "price_r2": round(price_metrics["r2"], 4),
        "return_mae": round(ret_metrics["mae"], 6),
        "return_mse": round(ret_metrics["mse"], 6),
        "return_rmse": round(ret_metrics["rmse"], 6),
        "directional_accuracy": round(da, 2),
    }


def evaluate_spark_predictions(
    pred_df: DataFrame,
    model_name: str,
    model_type: str = "spark_mllib",
    pred_col: str = "prediction",
    deployable: bool = True,
) -> Dict[str, Any]:
    pdf = pred_df.select("Close", "Target_Next_Close", "Target_Log_Return", pred_col).toPandas()
    return evaluate_return_predictions(
        current_close=pdf["Close"].to_numpy(),
        next_close=pdf["Target_Next_Close"].to_numpy(),
        actual_return=pdf["Target_Log_Return"].to_numpy(),
        pred_return=pdf[pred_col].to_numpy(),
        model_name=model_name,
        model_type=model_type,
        deployable=deployable,
    )


def evaluate_naive_baseline(df: DataFrame) -> Dict[str, Any]:
    pdf = df.select("Close", "Target_Next_Close", "Target_Log_Return").toPandas()
    zeros = np.zeros(len(pdf), dtype=float)
    return evaluate_return_predictions(
        current_close=pdf["Close"].to_numpy(),
        next_close=pdf["Target_Next_Close"].to_numpy(),
        actual_return=pdf["Target_Log_Return"].to_numpy(),
        pred_return=zeros,
        model_name="Naive_Persistence",
        model_type="baseline",
        deployable=False,
    )


def export_comparison_results(
    results: List[Dict[str, Any]],
    csv_path: Path,
    json_path: Path,
) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).sort_values(
        by=["price_rmse", "directional_accuracy"],
        ascending=[True, False],
    ).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")
    return df
