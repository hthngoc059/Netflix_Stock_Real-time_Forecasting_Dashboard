from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Tuple

import numpy as np

from src.training.evaluate import evaluate_return_predictions
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

logger = get_logger(__name__)


def _fit_predict_numpy_ar(
    train_series: np.ndarray,
    eval_series: np.ndarray,
    lags: int = 5,
    l2: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Ridge AR(p) fallback when statsmodels is unavailable."""
    def _build_design(series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_rows, y_rows = [], []
        for i in range(lags, len(series)):
            x_rows.append(series[i - lags : i][::-1])
            y_rows.append(series[i])
        return np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float)

    x_tr, y_tr = _build_design(train_series)
    x_aug = np.column_stack([np.ones(len(x_tr)), x_tr])
    reg = np.eye(x_aug.shape[1]) * l2
    reg[0, 0] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_tr)

    in_sample = np.zeros(len(train_series), dtype=float)
    in_sample[lags:] = x_aug @ weights

    full = np.concatenate([train_series[-lags:], eval_series])
    eval_preds = np.zeros(len(eval_series), dtype=float)
    for idx in range(len(eval_series)):
        vec = np.concatenate([[1.0], full[idx : idx + lags][::-1]])
        eval_preds[idx] = float(vec @ weights)
    return in_sample, eval_preds


def _walk_forward_sarimax(
    train_series: np.ndarray,
    eval_series: np.ndarray,
    order: Tuple[int, int, int] = (1, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        train_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit_res = model.fit(disp=False)
    in_sample = np.asarray(fit_res.fittedvalues, dtype=float)

    preds = []
    current_res = fit_res
    for val in eval_series:
        preds.append(float(current_res.forecast(steps=1)[0]))
        current_res = current_res.append([val], refit=False)
    return in_sample, np.asarray(preds, dtype=float)


def run_time_series_benchmarks(
    spark: SparkSession,
    train_df: DataFrame,
    val_df: DataFrame,
    test_df: DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> list[Dict[str, Any]]:
    results: list[Dict[str, Any]] = []

    train_val_df = train_df.unionByName(val_df).orderBy("Date")
    tv_pd = train_val_df.select("Date", "Close", "Target_Next_Close", "Target_Log_Return").toPandas()
    te_pd = test_df.select("Date", "Close", "Target_Next_Close", "Target_Log_Return").toPandas()

    tv_ret = tv_pd["Target_Log_Return"].to_numpy(dtype=float)
    te_ret = te_pd["Target_Log_Return"].to_numpy(dtype=float)

    try:
        import statsmodels  # noqa: F401
        in_arima, te_arima = _walk_forward_sarimax(tv_ret, te_ret, order=(1, 0, 1))
        arima_name = "ARIMA_1_0_1"

        in_sarima, te_sarima = _walk_forward_sarimax(
            tv_ret, te_ret, order=(1, 0, 1), seasonal_order=(1, 0, 0, 5)
        )
        results.append(
            evaluate_return_predictions(
                te_pd["Close"].to_numpy(),
                te_pd["Target_Next_Close"].to_numpy(),
                te_ret,
                te_sarima,
                model_name="SARIMA_1_0_1_5",
                model_type="time_series",
                deployable=False,
            )
        )
    except Exception as exc:
        logger.warning("Falling back to NumPy AR(5) benchmark (%s)", exc)
        in_arima, te_arima = _fit_predict_numpy_ar(tv_ret, te_ret, lags=5)
        arima_name = "AR_5_Fallback"

    results.append(
        evaluate_return_predictions(
            te_pd["Close"].to_numpy(),
            te_pd["Target_Next_Close"].to_numpy(),
            te_ret,
            te_arima,
            model_name=arima_name,
            model_type="time_series",
            deployable=False,
        )
    )

    # Hybrid ARIMA + Spark GBT on ARIMA residuals
    from pyspark.ml import Pipeline
    from pyspark.ml.regression import GBTRegressor
    from pyspark.sql import functions as F
    from src.training.data_prep import build_preprocessing_stages

    tv_pd["arima_pred"] = in_arima
    te_pd["arima_pred"] = te_arima

    tv_aug = spark.createDataFrame(tv_pd[["Date", "arima_pred"]])
    te_aug = spark.createDataFrame(te_pd[["Date", "arima_pred"]])

    train_res_df = (
        train_val_df.join(tv_aug, on="Date", how="inner")
        .withColumn("arima_residual", F.col("Target_Log_Return") - F.col("arima_pred"))
    )
    test_res_df = test_df.join(te_aug, on="Date", how="inner")

    stages = build_preprocessing_stages(feature_cols) + [
        GBTRegressor(
            featuresCol="raw_features",
            labelCol="arima_residual",
            predictionCol="pred_residual",
            maxIter=30,
            maxDepth=2,
            stepSize=0.05,
            subsamplingRate=0.8,
            seed=seed,
        )
    ]
    hybrid_model = Pipeline(stages=stages).fit(train_res_df)
    hybrid_pred_pd = (
        hybrid_model.transform(test_res_df)
        .select("Close", "Target_Next_Close", "Target_Log_Return", "arima_pred", "pred_residual")
        .toPandas()
    )
    hybrid_ret = hybrid_pred_pd["arima_pred"].to_numpy() + hybrid_pred_pd["pred_residual"].to_numpy()

    results.append(
        evaluate_return_predictions(
            hybrid_pred_pd["Close"].to_numpy(),
            hybrid_pred_pd["Target_Next_Close"].to_numpy(),
            hybrid_pred_pd["Target_Log_Return"].to_numpy(),
            hybrid_ret,
            model_name=f"Hybrid_{arima_name}_SparkGBT",
            model_type="hybrid",
            deployable=False,
        )
    )
    return results
