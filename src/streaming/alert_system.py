from typing import Any, Dict, List, Optional

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.config_loader import load_model_and_alert_config


def evaluate_alert_rules(row: Dict[str, Any], cfg: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Evaluate anomaly and price-movement alert rules on a single prediction dict."""
    if cfg is None:
        cfg = load_model_and_alert_config()["alerts"]

    alerts: List[str] = []
    messages: List[str] = []
    high_priority = False

    log_ret = row.get("Log_Return")
    pred_pct = row.get("Predicted_Change_Pct")
    pred_raw = row.get("prediction")
    close = row.get("Close")
    bb_upper = row.get("Bollinger_Upper")
    bb_lower = row.get("Bollinger_Lower")
    rsi = row.get("RSI_14")
    vol_ratio = row.get("Volume_Ratio_20")
    vol_5 = row.get("Rolling_Volatility_5")
    vol_21 = row.get("Rolling_Volatility_21")

    if log_ret is not None and abs(float(log_ret)) >= cfg["return_pct_threshold"]:
        alerts.append("SIGNIFICANT_PRICE_MOVE")
        messages.append(f"Daily log return {float(log_ret) * 100:+.2f}%")
        high_priority = True

    if pred_pct is not None and abs(float(pred_pct)) >= cfg["predicted_move_pct_threshold"] * 100.0:
        alerts.append("FORECAST_LARGE_MOVE")
        messages.append(f"Forecast move {float(pred_pct):+.2f}%")

    if (
        log_ret is not None
        and pred_raw is not None
        and abs(float(log_ret)) >= cfg["reversal_min_return"]
        and abs(float(pred_raw)) >= cfg["reversal_min_pred"]
        and (float(log_ret) > 0) != (float(pred_raw) > 0)
    ):
        alerts.append("TREND_REVERSAL")
        messages.append("Predicted direction opposes current return")

    if close is not None and bb_upper is not None and float(close) > float(bb_upper):
        alerts.append("BOLLINGER_BREAKOUT")
        messages.append(f"Close {float(close):.2f} above upper band {float(bb_upper):.2f}")
        high_priority = True
    elif close is not None and bb_lower is not None and float(close) < float(bb_lower):
        alerts.append("BOLLINGER_BREAKOUT")
        messages.append(f"Close {float(close):.2f} below lower band {float(bb_lower):.2f}")
        high_priority = True

    if rsi is not None:
        rsi_val = float(rsi)
        if rsi_val >= cfg["rsi_overbought"]:
            alerts.append("RSI_EXTREME")
            messages.append(f"RSI overbought ({rsi_val:.1f})")
        elif rsi_val <= cfg["rsi_oversold"]:
            alerts.append("RSI_EXTREME")
            messages.append(f"RSI oversold ({rsi_val:.1f})")

    if vol_ratio is not None and float(vol_ratio) >= cfg["volume_spike_ratio"]:
        alerts.append("VOLUME_ANOMALY")
        messages.append(f"Volume spike {float(vol_ratio):.2f}x 20d avg")

    if vol_5 is not None:
        v5 = float(vol_5)
        v21 = float(vol_21) if vol_21 is not None else 0.0
        if v5 >= cfg["volatility_threshold"] or (v21 > 0 and v5 >= cfg["volatility_ratio_threshold"] * v21):
            alerts.append("VOLATILITY_SPIKE")
            messages.append(f"5d volatility elevated ({v5:.4f})")
            high_priority = True

    if not alerts:
        severity = "NONE"
    elif high_priority or len(alerts) >= 3:
        severity = "HIGH"
    else:
        severity = "MEDIUM"

    return {
        "Alert_Flag": len(alerts) > 0,
        "Alert_Severity": severity,
        "Alert_Types": ",".join(alerts),
        "Alert_Message": " | ".join(messages),
    }


def apply_alerts(df: DataFrame, alert_config: Optional[Dict[str, float]] = None) -> DataFrame:
    """Attach alert flags, severity, types, and descriptions using native Spark SQL expressions."""
    cfg = alert_config or load_model_and_alert_config()["alerts"]

    sig_move = F.abs(F.col("Log_Return")) >= cfg["return_pct_threshold"]
    pred_move = F.abs(F.col("Predicted_Change_Pct") / 100.0) >= cfg["predicted_move_pct_threshold"]
    trend_rev = (
        (F.abs(F.col("Log_Return")) >= cfg["reversal_min_return"])
        & (F.abs(F.col("prediction")) >= cfg["reversal_min_pred"])
        & (F.signum(F.col("Log_Return")) != F.signum(F.col("prediction")))
    )
    bb_upper_break = F.col("Close") > F.col("Bollinger_Upper")
    bb_lower_break = F.col("Close") < F.col("Bollinger_Lower")
    bb_break = bb_upper_break | bb_lower_break
    rsi_ob = F.col("RSI_14") >= cfg["rsi_overbought"]
    rsi_os = F.col("RSI_14") <= cfg["rsi_oversold"]
    rsi_extreme = rsi_ob | rsi_os
    vol_spike = F.col("Volume_Ratio_20") >= cfg["volume_spike_ratio"]
    volatility_spike = (
        (F.col("Rolling_Volatility_5") >= cfg["volatility_threshold"])
        | (
            (F.col("Rolling_Volatility_21") > 0)
            & (F.col("Rolling_Volatility_5") >= cfg["volatility_ratio_threshold"] * F.col("Rolling_Volatility_21"))
        )
    )

    alert_types = F.concat_ws(
        ",",
        F.when(sig_move, F.lit("SIGNIFICANT_PRICE_MOVE")),
        F.when(pred_move, F.lit("FORECAST_LARGE_MOVE")),
        F.when(trend_rev, F.lit("TREND_REVERSAL")),
        F.when(bb_break, F.lit("BOLLINGER_BREAKOUT")),
        F.when(rsi_extreme, F.lit("RSI_EXTREME")),
        F.when(vol_spike, F.lit("VOLUME_ANOMALY")),
        F.when(volatility_spike, F.lit("VOLATILITY_SPIKE")),
    )

    alert_msg = F.concat_ws(
        " | ",
        F.when(sig_move, F.format_string("Daily log return %+.2f%%", F.col("Log_Return") * 100.0)),
        F.when(pred_move, F.format_string("Forecast move %+.2f%%", F.col("Predicted_Change_Pct"))),
        F.when(trend_rev, F.lit("Predicted direction opposes current return")),
        F.when(bb_upper_break, F.format_string("Close %.2f > BB upper %.2f", F.col("Close"), F.col("Bollinger_Upper"))),
        F.when(bb_lower_break, F.format_string("Close %.2f < BB lower %.2f", F.col("Close"), F.col("Bollinger_Lower"))),
        F.when(rsi_ob, F.format_string("RSI overbought (%.1f)", F.col("RSI_14"))),
        F.when(rsi_os, F.format_string("RSI oversold (%.1f)", F.col("RSI_14"))),
        F.when(vol_spike, F.format_string("Volume spike %.2fx 20d avg", F.col("Volume_Ratio_20"))),
        F.when(volatility_spike, F.format_string("5d volatility elevated (%.4f)", F.col("Rolling_Volatility_5"))),
    )

    alert_count = (
        sig_move.cast("int")
        + pred_move.cast("int")
        + trend_rev.cast("int")
        + bb_break.cast("int")
        + rsi_extreme.cast("int")
        + vol_spike.cast("int")
        + volatility_spike.cast("int")
    )

    alert_flag = alert_count > 0
    alert_severity = (
        F.when(~alert_flag, F.lit("NONE"))
        .when(sig_move | bb_break | volatility_spike | (alert_count >= 3), F.lit("HIGH"))
        .otherwise(F.lit("MEDIUM"))
    )

    return (
        df.withColumn("Alert_Flag", alert_flag)
        .withColumn("Alert_Severity", alert_severity)
        .withColumn("Alert_Types", alert_types)
        .withColumn("Alert_Message", alert_msg)
    )
