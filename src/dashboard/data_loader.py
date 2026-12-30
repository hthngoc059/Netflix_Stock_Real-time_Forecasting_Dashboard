import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.utils.config_loader import PROJECT_ROOT, load_model_and_alert_config, load_spark_config


def read_spark_parquet_dir(dir_path: Path) -> pd.DataFrame:
    if not dir_path.exists():
        return pd.DataFrame()
    files = sorted(
        p for p in dir_path.rglob("*.parquet")
        if p.is_file() and not p.name.startswith(".") and not p.name.startswith("_")
    )
    if not files:
        return pd.DataFrame()

    frames = []
    for file_path in files:
        try:
            table = pq.read_table(file_path)
            frames.append(table.to_pandas())
        except Exception:
            # Skip in-flight temporary parquet files written concurrently by Spark.
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_spark_json_dir(dir_path: Path) -> pd.DataFrame:
    if not dir_path.exists():
        return pd.DataFrame()
    files = sorted(
        p for p in dir_path.rglob("*.json")
        if p.is_file() and not p.name.startswith(".") and not p.name.startswith("_")
    )
    if not files:
        return pd.DataFrame()

    frames = []
    for file_path in files:
        try:
            if file_path.stat().st_size == 0:
                continue
            frames.append(pd.read_json(file_path, lines=True))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_spark_csv_dir(dir_path: Path) -> pd.DataFrame:
    if not dir_path.exists():
        return pd.DataFrame()
    if dir_path.is_file():
        return pd.read_csv(dir_path)
    files = sorted(
        p for p in dir_path.rglob("*.csv")
        if p.is_file() and not p.name.startswith(".") and not p.name.startswith("_")
    )
    if not files:
        return pd.DataFrame()
    frames = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_streaming_predictions(latest_per_date: bool = True) -> pd.DataFrame:
    spark_cfg = load_spark_config()
    df = read_spark_parquet_dir(Path(spark_cfg["output_predictions_parquet"]))
    if df.empty:
        df = read_spark_json_dir(Path(spark_cfg["output_predictions_json"]))
    if df.empty:
        return df

    df["Date"] = pd.to_datetime(df["Date"])
    if "Event_Time" in df.columns:
        df["Event_Time_dt"] = pd.to_datetime(df["Event_Time"], errors="coerce")
        df = df.sort_values(["Date", "Event_Time_dt"], ascending=[True, True])
    else:
        df = df.sort_values("Date")

    if latest_per_date:
        df = df.drop_duplicates(subset=["Date"], keep="last")

    return df.reset_index(drop=True)


def load_streaming_alerts() -> pd.DataFrame:
    spark_cfg = load_spark_config()
    df = read_spark_parquet_dir(Path(spark_cfg["output_alerts_parquet"]))
    if df.empty:
        df = read_spark_json_dir(Path(spark_cfg["output_alerts_json"]))
    if df.empty:
        return df

    df["Date"] = pd.to_datetime(df["Date"])
    dedup_cols = [c for c in ["Date", "Event_Time", "Alert_Types"] if c in df.columns]
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="last")

    sort_cols = [c for c in ["Date", "Event_Time"] if c in df.columns]
    df = df.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    return df


def load_model_metadata() -> Dict[str, Any]:
    cfg = load_model_and_alert_config()
    meta_path = Path(cfg["model"]["metadata_path"])
    if not meta_path.exists():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_historical_prices() -> pd.DataFrame:
    csv_path = PROJECT_ROOT / "data" / "raw" / "NFLX.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_evaluation_summary() -> Dict[str, pd.DataFrame]:
    output_dir = PROJECT_ROOT / "output"
    summary: Dict[str, pd.DataFrame] = {
        "final_test_metrics": read_spark_csv_dir(output_dir / "final_test_metrics.csv"),
        "final_test_predictions": read_spark_parquet_dir(output_dir / "final_test_predictions.parquet"),
        "backtesting_results": read_spark_csv_dir(output_dir / "backtesting_results.csv"),
        "backtesting_predictions": read_spark_parquet_dir(output_dir / "backtesting_predictions.parquet"),
        "ensemble_hybrid_results": read_spark_csv_dir(output_dir / "ensemble_hybrid_results"),
        "exp_a_comparison": read_spark_csv_dir(output_dir / "Experiment_A_All_Features" / "model_comparison.csv"),
        "exp_b_comparison": read_spark_csv_dir(output_dir / "Experiment_B_Reduced_Features" / "model_comparison.csv"),
        "exp_c_comparison": read_spark_csv_dir(output_dir / "Experiment_C_Return_Momentum" / "model_comparison.csv"),
        "tuning_results": read_spark_csv_dir(output_dir / "Experiment_A_All_Features" / "hyperparameter_tuning_results"),
    }

    hist_df = load_historical_prices()
    test_preds = summary["final_test_predictions"]
    if not test_preds.empty and not hist_df.empty:
        test_preds = test_preds.copy()
        test_preds["Date"] = pd.to_datetime(test_preds["Date"])
        test_preds["Target_Date"] = pd.to_datetime(test_preds["Target_Date"])
        merged = test_preds.merge(hist_df[["Date", "Close"]], on="Date", how="left")
        merged = merged.sort_values("Target_Date").reset_index(drop=True)
        merged["Actual_Next_Close"] = merged["Close"] * np.exp(merged["Next_Day_Log_Return"])
        merged["Predicted_Next_Close"] = merged["Close"] * np.exp(merged["prediction"])
        summary["final_test_predictions"] = merged

    return summary
