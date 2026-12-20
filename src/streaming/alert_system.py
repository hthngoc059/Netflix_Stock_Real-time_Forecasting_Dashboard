from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.utils.config_loader import get_model_config

if TYPE_CHECKING:
    from pyspark.sql import DataFrame

DEFAULT_ALERT_THRESHOLDS: Dict[str, float] = {
    "predicted_move_pct_threshold": 0.025,
    "actual_return_pct_threshold": 0.030,
    "volatility_zscore_threshold": 2.5,
    "rsi_overbought": 70.0,
    "rsi_oversold": 30.0,
    "volume_spike_ratio": 2.0,
}


def get_alert_thresholds() -> Dict[str, float]:
    cfg = get_model_config().get("alerts", {})
    merged = dict(DEFAULT_ALERT_THRESHOLDS)
    for key in merged:
        if key in cfg:
            merged[key] = float(cfg[key])
    return merged


def evaluate_alert_row(row: Dict[str, Any], thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Pure-Python alert evaluator mirroring Spark SQL rules for unit testing."""
    t = thresholds or get_alert_thresholds()
    alerts: List[str] = []

    pred_pct = row.get("Predicted_Change_Pct")
    log_ret = row.get("Log_Return")
    vol21 = row.get("Rolling_Volatility_21")
    rsi = row.get("RSI_14")
    close = row.get("Close")
    bb_upper = row.get("Bollinger_Upper")
    bb_lower = row.get("Bollinger_Lower")
    vol_ratio = row.get("Volume_Ratio_20")
    lag1 = row.get("Return_Lag_1")
    lag2 = row.get("Return_Lag_2")

    if pred_pct is not None:
        if pred_pct >= t["predicted_move_pct_threshold"]:
            alerts.append("PREDICTED_SURGE")
        elif pred_pct <= -t["predicted_move_pct_threshold"]:
            alerts.append("PREDICTED_DROP")

    if log_ret is not None:
        if log_ret >= t["actual_return_pct_threshold"]:
            alerts.append("ACTUAL_PRICE_SPIKE")
        elif log_ret <= -t["actual_return_pct_threshold"]:
            alerts.append("ACTUAL_PRICE_DROP")

        if vol21 is not None and vol21 > 0 and abs(log_ret) / vol21 >= t["volatility_zscore_threshold"]:
            alerts.append("VOLATILITY_ANOMALY")

    if rsi is not None:
        if rsi >= t["rsi_overbought"]:
            alerts.append("RSI_OVERBOUGHT")
        elif rsi <= t["rsi_oversold"]:
            alerts.append("RSI_OVERSOLD")

    if close is not None:
        if bb_upper is not None and close > bb_upper:
            alerts.append("BOLLINGER_BREAKOUT_UPPER")
        if bb_lower is not None and close < bb_lower:
            alerts.append("BOLLINGER_BREAKOUT_LOWER")

    if vol_ratio is not None and vol_ratio >= t["volume_spike_ratio"]:
        alerts.append("VOLUME_SURGE")

    if None not in (log_ret, lag1, lag2):
        if log_ret > 0 and lag1 > 0 and lag2 > 0:
            alerts.append("CONSECUTIVE_UP_TREND")
        elif log_ret < 0 and lag1 < 0 and lag2 < 0:
            alerts.append("CONSECUTIVE_DOWN_TREND")

    high_triggers = {"PREDICTED_SURGE", "PREDICTED_DROP", "ACTUAL_PRICE_SPIKE", "ACTUAL_PRICE_DROP", "VOLATILITY_ANOMALY"}
    if not alerts:
        level = "NORMAL"
    elif len(alerts) >= 2 or any(a in high_triggers for a in alerts):
        level = "HIGH"
    else:
        level = "MEDIUM"

    return {
        "Alert_Triggered": len(alerts) > 0,
        "Alert_Level": level,
        "Alert_Types": ",".join(alerts),
        "Alert_Message": (
            f"[{level}] {', '.join(alerts)} | Close={close:.2f}, PredClose={row.get('Predicted_Close', 0.0):.2f}"
            if alerts and close is not None
            else "No anomaly detected"
        ),
    }


def detect_alerts(df: DataFrame, thresholds: Optional[Dict[str, float]] = None) -> DataFrame:
    from pyspark.sql import functions as F

    t = thresholds or get_alert_thresholds()

    cond_pred_move = (
        F.when(F.col("Predicted_Change_Pct") >= t["predicted_move_pct_threshold"], F.lit("PREDICTED_SURGE"))
        .when(F.col("Predicted_Change_Pct") <= -t["predicted_move_pct_threshold"], F.lit("PREDICTED_DROP"))
    )
    cond_actual_move = (
        F.when(F.col("Log_Return") >= t["actual_return_pct_threshold"], F.lit("ACTUAL_PRICE_SPIKE"))
        .when(F.col("Log_Return") <= -t["actual_return_pct_threshold"], F.lit("ACTUAL_PRICE_DROP"))
    )
    cond_vol_anom = F.when(
        (F.col("Rolling_Volatility_21") > 0)
        & ((F.abs(F.col("Log_Return")) / F.col("Rolling_Volatility_21")) >= t["volatility_zscore_threshold"]),
        F.lit("VOLATILITY_ANOMALY"),
    )
    cond_rsi = (
        F.when(F.col("RSI_14") >= t["rsi_overbought"], F.lit("RSI_OVERBOUGHT"))
        .when(F.col("RSI_14") <= t["rsi_oversold"], F.lit("RSI_OVERSOLD"))
    )
    cond_bb = (
        F.when(F.col("Close") > F.col("Bollinger_Upper"), F.lit("BOLLINGER_BREAKOUT_UPPER"))
        .when(F.col("Close") < F.col("Bollinger_Lower"), F.lit("BOLLINGER_BREAKOUT_LOWER"))
    )
    cond_vol_surge = F.when(F.col("Volume_Ratio_20") >= t["volume_spike_ratio"], F.lit("VOLUME_SURGE"))
    cond_trend = (
        F.when(
            (F.col("Log_Return") > 0) & (F.col("Return_Lag_1") > 0) & (F.col("Return_Lag_2") > 0),
            F.lit("CONSECUTIVE_UP_TREND"),
        )
        .when(
            (F.col("Log_Return") < 0) & (F.col("Return_Lag_1") < 0) & (F.col("Return_Lag_2") < 0),
            F.lit("CONSECUTIVE_DOWN_TREND"),
        )
    )

    df = df.withColumn(
        "_raw_alerts",
        F.array(cond_pred_move, cond_actual_move, cond_vol_anom, cond_rsi, cond_bb, cond_vol_surge, cond_trend),
    )
    df = df.withColumn("_alerts", F.expr("filter(_raw_alerts, x -> x is not null)"))
    df = df.withColumn("Alert_Triggered", F.size(F.col("_alerts")) > 0)
    df = df.withColumn("Alert_Types", F.concat_ws(",", F.col("_alerts")))

    is_high = (
        (F.size(F.col("_alerts")) >= 2)
        | F.array_contains(F.col("_alerts"), "PREDICTED_SURGE")
        | F.array_contains(F.col("_alerts"), "PREDICTED_DROP")
        | F.array_contains(F.col("_alerts"), "ACTUAL_PRICE_SPIKE")
        | F.array_contains(F.col("_alerts"), "ACTUAL_PRICE_DROP")
        | F.array_contains(F.col("_alerts"), "VOLATILITY_ANOMALY")
    )
    df = df.withColumn(
        "Alert_Level",
        F.when(~F.col("Alert_Triggered"), F.lit("NORMAL"))
        .when(is_high, F.lit("HIGH"))
        .otherwise(F.lit("MEDIUM")),
    )
    df = df.withColumn(
        "Alert_Message",
        F.when(
            F.col("Alert_Triggered"),
            F.format_string(
                "[%s] %s | Close=%.2f, PredClose=%.2f (%.2f%%)",
                F.col("Alert_Level"),
                F.col("Alert_Types"),
                F.col("Close"),
                F.col("Predicted_Close"),
                F.col("Predicted_Change_Pct") * F.lit(100.0),
            ),
        ).otherwise(F.lit("No anomaly detected")),
    )
    return df.drop("_raw_alerts", "_alerts")
