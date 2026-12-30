import os
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def resolve_project_path(raw_path: str) -> Path:
    """Resolve Docker '/app/...' paths cleanly to local repo paths when outside Docker."""
    path = Path(raw_path)
    if path.exists():
        return path
    if raw_path.startswith("/app/"):
        relative = raw_path[len("/app/"):]
        return PROJECT_ROOT / relative
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


def _load_yaml(filename: str) -> Dict[str, Any]:
    file_path = CONFIGS_DIR / filename
    if not file_path.exists():
        return {}
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_kafka_config() -> Dict[str, Any]:
    cfg = _load_yaml("kafka_config.yaml").get("kafka", {})
    return {
        "bootstrap_servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", cfg.get("bootstrap_servers", "localhost:29092")),
        "topic": os.getenv("KAFKA_TOPIC", cfg.get("topic", "nflx-stock-stream")),
        "num_partitions": int(os.getenv("KAFKA_NUM_PARTITIONS", cfg.get("num_partitions", 3))),
        "replication_factor": int(os.getenv("KAFKA_REPLICATION_FACTOR", cfg.get("replication_factor", 1))),
        "consumer_group": os.getenv("KAFKA_CONSUMER_GROUP", cfg.get("consumer_group", "nflx-spark-streaming-group")),
        "starting_offsets": os.getenv("KAFKA_STARTING_OFFSETS", cfg.get("starting_offsets", "earliest")),
        "ticker": os.getenv("TICKER", cfg.get("ticker", "NFLX")),
        "producer_mode": os.getenv("PRODUCER_MODE", cfg.get("producer_mode", "auto")).lower(),
        "poll_interval_seconds": float(os.getenv("POLL_INTERVAL_SECONDS", cfg.get("poll_interval_seconds", 5))),
        "warmup_days": int(os.getenv("WARMUP_DAYS", cfg.get("warmup_days", 35))),
        "history_period": os.getenv("YFINANCE_HISTORY_PERIOD", cfg.get("history_period", "120d")),
    }


def load_spark_config() -> Dict[str, Any]:
    cfg = _load_yaml("spark_config.yaml").get("spark", {})
    return {
        "app_name": os.getenv("SPARK_APP_NAME", cfg.get("app_name", "Netflix_RealTime_Forecasting_Streaming")),
        "master": os.getenv("SPARK_MASTER", cfg.get("master", "local[*]")),
        "log_level": os.getenv("SPARK_LOG_LEVEL", cfg.get("log_level", "WARN")),
        "shuffle_partitions": int(os.getenv("SPARK_SHUFFLE_PARTITIONS", cfg.get("shuffle_partitions", 8))),
        "adaptive_enabled": str(cfg.get("adaptive_enabled", True)).lower() == "true",
        "trigger_interval": os.getenv("SPARK_TRIGGER_INTERVAL", cfg.get("trigger_interval", "5 seconds")),
        "max_offsets_per_trigger": int(os.getenv("SPARK_MAX_OFFSETS_PER_TRIGGER", cfg.get("max_offsets_per_trigger", 100))),
        "history_window_days": int(os.getenv("HISTORY_WINDOW_DAYS", cfg.get("history_window_days", 90))),
        "driver_memory": os.getenv("SPARK_DRIVER_MEMORY", cfg.get("driver_memory", "2g")),
        "executor_memory": os.getenv("SPARK_EXECUTOR_MEMORY", cfg.get("executor_memory", "2g")),
        "checkpoint_dir": str(resolve_project_path(os.getenv("CHECKPOINT_DIR", cfg.get("checkpoint_dir", "/app/checkpoints/streaming_predictions")))),
        "streaming_cache_path": str(resolve_project_path(os.getenv("STREAMING_CACHE_PATH", cfg.get("streaming_cache_path", "/app/data/streaming_cache/history.parquet")))),
        "output_predictions_parquet": str(resolve_project_path(os.getenv("OUTPUT_PRED_PARQUET", cfg.get("output_predictions_parquet", "/app/output/streaming_predictions/parquet")))),
        "output_predictions_json": str(resolve_project_path(os.getenv("OUTPUT_PRED_JSON", cfg.get("output_predictions_json", "/app/output/streaming_predictions/json")))),
        "output_alerts_parquet": str(resolve_project_path(os.getenv("OUTPUT_ALERT_PARQUET", cfg.get("output_alerts_parquet", "/app/output/streaming_alerts/parquet")))),
        "output_alerts_json": str(resolve_project_path(os.getenv("OUTPUT_ALERT_JSON", cfg.get("output_alerts_json", "/app/output/streaming_alerts/json")))),
    }


def load_model_and_alert_config() -> Dict[str, Any]:
    raw = _load_yaml("model_config.yaml")
    model_cfg = raw.get("model", {})
    alert_cfg = raw.get("alerts", {})
    return {
        "model": {
            "model_path": str(resolve_project_path(os.getenv("MODEL_PATH", model_cfg.get("model_path", "/app/models/best_model")))),
            "metadata_path": str(resolve_project_path(os.getenv("MODEL_METADATA_PATH", model_cfg.get("metadata_path", "/app/models/model_metadata.json")))),
            "target_column": model_cfg.get("target_column", "Next_Day_Log_Return"),
            "prediction_column": model_cfg.get("prediction_column", "prediction"),
        },
        "alerts": {
            "return_pct_threshold": float(os.getenv("ALERT_RETURN_THRESHOLD", alert_cfg.get("return_pct_threshold", 0.025))),
            "predicted_move_pct_threshold": float(os.getenv("ALERT_PRED_MOVE_THRESHOLD", alert_cfg.get("predicted_move_pct_threshold", 0.015))),
            "volatility_threshold": float(os.getenv("ALERT_VOLATILITY_THRESHOLD", alert_cfg.get("volatility_threshold", 0.035))),
            "volatility_ratio_threshold": float(os.getenv("ALERT_VOLATILITY_RATIO", alert_cfg.get("volatility_ratio_threshold", 1.5))),
            "rsi_overbought": float(os.getenv("ALERT_RSI_OVERBOUGHT", alert_cfg.get("rsi_overbought", 70.0))),
            "rsi_oversold": float(os.getenv("ALERT_RSI_OVERSOLD", alert_cfg.get("rsi_oversold", 30.0))),
            "volume_spike_ratio": float(os.getenv("ALERT_VOLUME_SPIKE_RATIO", alert_cfg.get("volume_spike_ratio", 2.0))),
            "reversal_min_return": float(os.getenv("ALERT_REVERSAL_MIN_RETURN", alert_cfg.get("reversal_min_return", 0.005))),
            "reversal_min_pred": float(os.getenv("ALERT_REVERSAL_MIN_PRED", alert_cfg.get("reversal_min_pred", 0.001))),
        },
    }




def get_kafka_config() -> Dict[str, Any]:
    """M3-compatible wrapper returning nested {kafka, producer} dict.

    Adapted from Member 3's config_loader.py (branch kafka-producer)
    so any M3-style caller can still read the config via the old API.
    """
    cfg = load_kafka_config()
    return {
        "kafka": {
            "bootstrap_servers": cfg["bootstrap_servers"],
            "topic": cfg["topic"],
            "num_partitions": cfg["num_partitions"],
            "replication_factor": cfg["replication_factor"],
            "consumer_group": cfg["consumer_group"],
            "starting_offsets": cfg["starting_offsets"],
        },
        "producer": {
            "ticker": cfg["ticker"],
            "history_period": cfg["history_period"],
            "interval": "1d",
            "poll_interval_seconds": cfg["poll_interval_seconds"],
            "warmup_days": cfg["warmup_days"],
            "request_timeout_seconds": 15,
        },
    }