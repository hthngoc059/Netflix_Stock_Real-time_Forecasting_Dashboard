import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from kafka import KafkaProducer
from kafka.errors import KafkaError

try:
    import yfinance as yf
except ImportError:
    yf = None

from src.streaming.kafka_admin import ensure_topic
from src.streaming.schemas import validate_stock_message   
from src.utils.config_loader import PROJECT_ROOT, load_kafka_config
from src.utils.logger import get_logger

logger = get_logger("nflx_producer")

_RUNNING = True


def _handle_shutdown(signum, frame) -> None:
    global _RUNNING
    logger.info("Received shutdown signal (%s). Stopping producer...", signum)
    _RUNNING = False


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])

    normalized = df.copy()
    if isinstance(normalized.columns, pd.MultiIndex):
        normalized.columns = [col[0] if isinstance(col, tuple) else col for col in normalized.columns]

    if "Date" not in normalized.columns:
        normalized = normalized.reset_index()

    if "Datetime" in normalized.columns and "Date" not in normalized.columns:
        normalized = normalized.rename(columns={"Datetime": "Date"})

    if "Adj Close" not in normalized.columns:
        normalized["Adj Close"] = normalized["Close"]

    required = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    normalized = normalized[required].copy()
    normalized["Date"] = pd.to_datetime(normalized["Date"]).dt.strftime("%Y-%m-%d")

    for col in ["Open", "High", "Low", "Close", "Adj Close"]:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")
    normalized["Volume"] = pd.to_numeric(normalized["Volume"], errors="coerce").fillna(0).astype("int64")

    normalized = normalized.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    normalized = normalized.drop_duplicates(subset=["Date"], keep="last")
    return normalized.sort_values("Date").reset_index(drop=True)


def build_stock_message(ticker: str, row: Dict[str, Any], source: str) -> Dict[str, Any]:
    close_val = float(row["Close"])
    adj_close = float(row.get("Adj Close", close_val))
    msg = {
        "Ticker": ticker,
        "Date": str(row["Date"])[:10],
        "Open": round(float(row["Open"]), 6),
        "High": round(float(row["High"]), 6),
        "Low": round(float(row["Low"]), 6),
        "Close": round(close_val, 6),
        "Adj Close": round(adj_close, 6),
        "Volume": int(row["Volume"]),
        "Event_Time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "Source": source,
    }
    validate_stock_message(msg)   
    return msg


def fetch_yfinance_history(ticker: str, period: str = "120d", interval: str = "1d") -> pd.DataFrame:
    if yf is None:
        raise ImportError("yfinance package is required for Yahoo Finance API fetching.")
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period, interval=interval, auto_adjust=False)
    if hist is None or hist.empty:
        hist = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    return normalize_ohlcv_dataframe(hist)


def fetch_latest_quote(ticker: str) -> Optional[Dict[str, Any]]:
    if yf is None:
        raise ImportError("yfinance package is required for Yahoo Finance API fetching.")
    daily = fetch_yfinance_history(ticker, period="5d", interval="1d")
    if daily.empty:
        return None

    latest = daily.iloc[-1].to_dict()
    try:
        intraday = yf.Ticker(ticker).history(period="1d", interval="1m", auto_adjust=False)
        if intraday is not None and not intraday.empty:
            if isinstance(intraday.columns, pd.MultiIndex):
                intraday.columns = [col[0] if isinstance(col, tuple) else col for col in intraday.columns]
            intraday_date = pd.to_datetime(intraday.index[-1]).strftime("%Y-%m-%d")
            latest["Date"] = intraday_date
            latest["Open"] = float(intraday["Open"].iloc[0])
            latest["High"] = float(intraday["High"].max())
            latest["Low"] = float(intraday["Low"].min())
            latest["Close"] = float(intraday["Close"].iloc[-1])
            latest["Adj Close"] = latest["Close"]
            latest["Volume"] = int(intraday["Volume"].sum())
    except Exception:
        pass
    return latest


def load_csv_fallback(csv_path: Path, tail_rows: int = 120) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Fallback CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    normalized = normalize_ohlcv_dataframe(df)
    return normalized.tail(tail_rows).reset_index(drop=True)


def create_kafka_producer(
    bootstrap_servers: str,
    max_retries: int = 20,
    retry_delay: float = 3.0,
) -> KafkaProducer:
    for attempt in range(1, max_retries + 1):
        try:
            producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                key_serializer=lambda k: str(k).encode("utf-8"),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
            )
            logger.info("Connected KafkaProducer to %s.", bootstrap_servers)
            return producer
        except KafkaError as exc:
            logger.warning(
                "Kafka broker unavailable (attempt %d/%d): %s. Retrying in %.1fs...",
                attempt,
                max_retries,
                exc,
                retry_delay,
            )
            time.sleep(retry_delay)
    raise RuntimeError(f"Failed to create KafkaProducer at {bootstrap_servers}")


def _send_message(producer: KafkaProducer, topic: str, message: Dict[str, Any]) -> None:
    future = producer.send(topic, key=message["Ticker"], value=message)
    future.get(timeout=10)


def run_producer() -> None:
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    cfg = load_kafka_config()
    bootstrap_servers = cfg["bootstrap_servers"]
    topic = cfg["topic"]
    ticker = cfg["ticker"]
    mode = cfg["producer_mode"]
    poll_interval = cfg["poll_interval_seconds"]
    warmup_days = cfg["warmup_days"]
    history_period = cfg["history_period"]

    ensure_topic(
        bootstrap_servers=bootstrap_servers,
        topic=topic,
        num_partitions=cfg["num_partitions"],
        replication_factor=cfg["replication_factor"],
    )
    producer = create_kafka_producer(bootstrap_servers)

    try:
        source_label = "yfinance_history"
        try:
            history_df = fetch_yfinance_history(ticker, period=history_period, interval="1d")
            if history_df.empty:
                raise ValueError("Yahoo Finance returned an empty history DataFrame.")
            logger.info("Fetched %d daily bars for %s from Yahoo Finance.", len(history_df), ticker)
        except Exception as exc:
            logger.warning("Yahoo Finance fetch failed (%s). Falling back to local NFLX.csv.", exc)
            history_df = load_csv_fallback(PROJECT_ROOT / "data" / "raw" / "NFLX.csv")
            source_label = "csv_fallback"

        if len(history_df) > warmup_days and mode != "live":
            warmup_df = history_df.iloc[:warmup_days]
            stream_df = history_df.iloc[warmup_days:]
        elif len(history_df) > 1 and mode == "live":
            warmup_df = history_df.iloc[:-1]
            stream_df = history_df.iloc[-1:]
        else:
            warmup_df = history_df.iloc[0:0]
            stream_df = history_df

        for _, row in warmup_df.iterrows():
            if not _RUNNING:
                break
            msg = build_stock_message(ticker, row.to_dict(), f"{source_label}_warmup")
            _send_message(producer, topic, msg)
            time.sleep(0.02)
        if not warmup_df.empty:
            logger.info("Sent %d warmup bars to '%s'.", len(warmup_df), topic)

        last_sent_signature = None
        for _, row in stream_df.iterrows():
            if not _RUNNING:
                break
            msg = build_stock_message(ticker, row.to_dict(), source_label)
            _send_message(producer, topic, msg)
            last_sent_signature = (msg["Date"], msg["Close"], msg["Volume"])
            logger.info(
                "Published [%s] Date=%s Close=%.2f Volume=%d",
                msg["Source"],
                msg["Date"],
                msg["Close"],
                msg["Volume"],
            )
            time.sleep(poll_interval)

        if mode == "replay" or source_label == "csv_fallback":
            logger.info("Replay finished. Producer idling until shutdown.")
            while _RUNNING:
                time.sleep(poll_interval)
            return

        logger.info("Entering live Yahoo Finance polling loop (interval=%.1fs).", poll_interval)
        while _RUNNING:
            try:
                latest = fetch_latest_quote(ticker)
                if latest is not None:
                    msg = build_stock_message(ticker, latest, "yfinance_live")
                    sig = (msg["Date"], msg["Close"], msg["Volume"])
                    if sig != last_sent_signature:
                        _send_message(producer, topic, msg)
                        last_sent_signature = sig
                        logger.info(
                            "Published [yfinance_live] Date=%s Close=%.2f Volume=%d",
                            msg["Date"],
                            msg["Close"],
                            msg["Volume"],
                        )
                    else:
                        logger.debug("Quote unchanged (Date=%s Close=%.2f).", msg["Date"], msg["Close"])
            except Exception as exc:
                logger.warning("Live polling error: %s", exc)
            time.sleep(poll_interval)
    finally:
        producer.flush()
        producer.close()
        logger.info("KafkaProducer closed.")


if __name__ == "__main__":
    run_producer()