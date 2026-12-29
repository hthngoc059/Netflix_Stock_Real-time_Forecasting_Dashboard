"""Kafka message schema & validation for Netflix stock streaming.

Adapted from Member 3's schemas.py (branch kafka-producer),
aligned to the M4 streaming pipeline schema (PascalCase fields).
"""

import math
from datetime import date
from typing import Any, Dict


REQUIRED_MESSAGE_FIELDS = (
    "Ticker",
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Event_Time",
    "Source",
)


def validate_stock_message(msg: Dict[str, Any]) -> None:
    """Validate một Kafka message theo schema M4.

    - Đủ 10 field bắt buộc, không None
    - Date: string 'YYYY-MM-DD' hoặc datetime.date
    - Open/High/Low/Close/Adj Close: finite và > 0
    - Volume: >= 0
    """
    missing = [k for k in REQUIRED_MESSAGE_FIELDS if k not in msg or msg[k] is None]
    if missing:
        raise ValueError(f"Missing required streaming fields: {missing}")

    d = msg["Date"]
    if isinstance(d, str):
        try:
            if date.fromisoformat(d).isoformat() != d:
                raise ValueError("Date must use YYYY-MM-DD")
        except ValueError:
            raise ValueError("Date must use YYYY-MM-DD")
    elif not isinstance(d, date):
        raise ValueError("Date must be string YYYY-MM-DD or date object")

    for field in ("Open", "High", "Low", "Close", "Adj Close"):
        val = msg[field]
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{field} must be finite and positive")

    if not isinstance(msg["Volume"], (int, float)) or msg["Volume"] < 0:
        raise ValueError("Volume cannot be negative")


def get_kafka_spark_schema():
    """Trả về StructType cho Spark from_json() — 10 field PascalCase."""
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

    return StructType([
        StructField("Ticker", StringType(), True),
        StructField("Date", StringType(), True),
        StructField("Open", DoubleType(), True),
        StructField("High", DoubleType(), True),
        StructField("Low", DoubleType(), True),
        StructField("Close", DoubleType(), True),
        StructField("Adj Close", DoubleType(), True),
        StructField("Volume", LongType(), True),
        StructField("Event_Time", StringType(), True),
        StructField("Source", StringType(), True),
    ])