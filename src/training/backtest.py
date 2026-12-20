import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from config import DATE_COLUMN
from src.training.evaluate import evaluate_return_predictions
from src.utils.config_loader import (
    BACKTEST_RESULTS_CSV,
    BACKTEST_SUMMARY_JSON,
    get_model_config,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_walk_forward_backtest(
    df: DataFrame,
    fit_predict_fn: Callable[[DataFrame, DataFrame], PipelineModel],
    model_name: str,
    initial_train_ratio: float | None = None,
    step_size: int | None = None,
    min_test_size: int | None = None,
    csv_path: Path = BACKTEST_RESULTS_CSV,
    json_path: Path = BACKTEST_SUMMARY_JSON,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Run expanding-window walk-forward backtest on chronologically ordered data."""
    cfg = get_model_config().get("backtest", {})
    initial_train_ratio = initial_train_ratio or float(cfg.get("initial_train_ratio", 0.60))
    step_size = step_size or int(cfg.get("step_size", 25))
    min_test_size = min_test_size or int(cfg.get("min_test_size", 20))

    w = Window.orderBy(DATE_COLUMN)
    indexed = df.withColumn("_bt_idx", F.row_number().over(w) - 1).cache()
    total = indexed.count()

    start_idx = max(60, int(math.floor(total * initial_train_ratio)))
    fold_rows: List[Dict[str, Any]] = []
    all_actual_ret: List[float] = []
    all_pred_ret: List[float] = []
    all_cur_close: List[float] = []
    all_next_close: List[float] = []

    fold_id = 1
    cursor = start_idx
    while cursor < total:
        end_idx = min(cursor + step_size, total)
        if end_idx - cursor < min_test_size and fold_id > 1:
            # Merge small trailing tail into previous pass or extend final fold
            break

        tr_fold = indexed.filter(F.col("_bt_idx") < cursor).drop("_bt_idx").cache()
        te_fold = (
            indexed.filter((F.col("_bt_idx") >= cursor) & (F.col("_bt_idx") < end_idx))
            .drop("_bt_idx")
            .cache()
        )

        # Reserve trailing 15% of tr_fold as internal validation slice for ensemble/hybrid fits
        val_cut = max(30, int(cursor * 0.85))
        tr_sub = indexed.filter(F.col("_bt_idx") < val_cut).drop("_bt_idx")
        va_sub = indexed.filter((F.col("_bt_idx") >= val_cut) & (F.col("_bt_idx") < cursor)).drop("_bt_idx")

        model = fit_predict_fn(tr_sub, va_sub)
        pred_pdf = (
            model.transform(te_fold)
            .select("Date", "Close", "Target_Next_Close", "Target_Log_Return", "prediction")
            .orderBy("Date")
            .toPandas()
        )

        cur_c = pred_pdf["Close"].to_numpy(dtype=float)
        nxt_c = pred_pdf["Target_Next_Close"].to_numpy(dtype=float)
        act_r = pred_pdf["Target_Log_Return"].to_numpy(dtype=float)
        prd_r = np.clip(pred_pdf["prediction"].to_numpy(dtype=float), -0.5, 0.5)

        metrics = evaluate_return_predictions(
            cur_c,
            nxt_c,
            act_r,
            prd_r,
            model_name=model_name,
            deployable=True,
        )

        # Long-only directional signal cumulative return vs buy-and-hold over fold
        strat_ret = float(np.expm1(np.sum(np.where(prd_r > 0, act_r, 0.0))) * 100.0)
        bh_ret = float(np.expm1(np.sum(act_r)) * 100.0)

        fold_rows.append(
            {
                "fold": fold_id,
                "train_rows": int(tr_fold.count()),
                "test_rows": len(pred_pdf),
                "start_date": str(pred_pdf["Date"].iloc[0]),
                "end_date": str(pred_pdf["Date"].iloc[-1]),
                "price_mae": metrics["price_mae"],
                "price_mse": metrics["price_mse"],
                "price_rmse": metrics["price_rmse"],
                "return_rmse": metrics["return_rmse"],
                "directional_accuracy": metrics["directional_accuracy"],
                "strategy_return_pct": round(strat_ret, 2),
                "buy_hold_return_pct": round(bh_ret, 2),
            }
        )

        all_cur_close.extend(cur_c.tolist())
        all_next_close.extend(nxt_c.tolist())
        all_actual_ret.extend(act_r.tolist())
        all_pred_ret.extend(prd_r.tolist())

        tr_fold.unpersist()
        te_fold.unpersist()
        fold_id += 1
        cursor = end_idx

    indexed.unpersist()

    overall = evaluate_return_predictions(
        np.asarray(all_cur_close),
        np.asarray(all_next_close),
        np.asarray(all_actual_ret),
        np.asarray(all_pred_ret),
        model_name=model_name,
    )
    overall_strat = float(
        np.expm1(np.sum(np.where(np.asarray(all_pred_ret) > 0, np.asarray(all_actual_ret), 0.0))) * 100.0
    )
    overall_bh = float(np.expm1(np.sum(np.asarray(all_actual_ret))) * 100.0)

    folds_df = pd.DataFrame(fold_rows)
    summary = {
        "model_name": model_name,
        "num_folds": len(fold_rows),
        "total_out_of_sample_days": int(len(all_actual_ret)),
        "overall_price_mae": overall["price_mae"],
        "overall_price_mse": overall["price_mse"],
        "overall_price_rmse": overall["price_rmse"],
        "overall_return_rmse": overall["return_rmse"],
        "overall_directional_accuracy": overall["directional_accuracy"],
        "overall_strategy_return_pct": round(overall_strat, 2),
        "overall_buy_hold_return_pct": round(overall_bh, 2),
        "mean_fold_price_rmse": round(float(folds_df["price_rmse"].mean()), 4) if not folds_df.empty else None,
        "std_fold_price_rmse": round(float(folds_df["price_rmse"].std(ddof=0)), 4) if not folds_df.empty else None,
    }

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Walk-forward backtest (%d folds, %d days): Overall Price RMSE=%.4f, DA=%.2f%%",
        summary["num_folds"],
        summary["total_out_of_sample_days"],
        summary["overall_price_rmse"],
        summary["overall_directional_accuracy"],
    )
    return folds_df, summary
