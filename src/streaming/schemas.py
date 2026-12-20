from datetime import datetime, timezone
from typing import Any, Dict

REQUIRED_MESSAGE_FIELDS = (
    "symbol",
    "date",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "source",
    "interval",
    "ingested_at",
)


def build_stock_message(
    symbol: str,
    date_str: str,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    adj_close_price: float,
    volume: int,
    source: str = "yfinance",
    interval: str = "1d",
    timestamp_str: str | None = None,
) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    msg = {
        "symbol": str(symbol).upper(),
        "date": str(date_str)[:10],
        "timestamp": timestamp_str or f"{str(date_str)[:10]}T21:00:00Z",
        "open": float(open_price),
        "high": float(high_price),
        "low": float(low_price),
        "close": float(close_price),
        "adj_close": float(adj_close_price),
        "volume": int(volume),
        "source": str(source),
        "interval": str(interval),
        "ingested_at": now_iso,
    }
    validate_stock_message(msg)
    return msg


def validate_stock_message(msg: Dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_MESSAGE_FIELDS if k not in msg or msg[k] is None]
    if missing:
        raise ValueError(f"Missing required streaming fields: {missing}")
    if msg["close"] <= 0 or msg["open"] <= 0 or msg["high"] <= 0 or msg["low"] <= 0:
        raise ValueError("OHLC prices must be positive")
    if msg["volume"] < 0:
        raise ValueError("Volume cannot be negative")


def get_kafka_spark_schema():
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

    return StructType(
        [
            StructField("symbol", StringType(), nullable=False),
            StructField("date", StringType(), nullable=False),
            StructField("timestamp", StringType(), nullable=True),
            StructField("open", DoubleType(), nullable=False),
            StructField("high", DoubleType(), nullable=False),
            StructField("low", DoubleType(), nullable=False),
            StructField("close", DoubleType(), nullable=False),
            StructField("adj_close", DoubleType(), nullable=False),
            StructField("volume", LongType(), nullable=False),
            StructField("source", StringType(), nullable=True),
            StructField("interval", StringType(), nullable=True),
            StructField("ingested_at", StringType(), nullable=True),
        ]
    )
