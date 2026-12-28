import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RAW_DATA_PATH
from src.streaming.kafka_admin import ensure_topic
from src.streaming.schemas import build_stock_message
from src.utils.config_loader import get_kafka_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def fetch_yahoo_finance_bars(
    ticker: str = "NFLX",
    period: str = "3mo",
    interval: str = "1d",
    timeout: int = 15,
) -> List[Dict[str, Any]]:
    """Fetch OHLCV bars via yfinance, falling back to Yahoo Finance v8 chart JSON API."""
    try:
        import yfinance as yf

        hist = yf.Ticker(ticker).history(
            period=period, interval=interval, auto_adjust=False, timeout=timeout
        )
        if hist is not None and not hist.empty:
            hist = hist.reset_index()
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [c[0] for c in hist.columns]

            date_col = "Date" if "Date" in hist.columns else "Datetime"
            messages: List[Dict[str, Any]] = []
            for _, row in hist.iterrows():
                try:
                    dt_val = pd.to_datetime(row[date_col], utc=True)
                    if pd.isna(dt_val):
                        raise ValueError("Missing trading date")
                    adj = row.get("Adj Close")
                    message = build_stock_message(
                        symbol=ticker,
                        date_str=dt_val.strftime("%Y-%m-%d"),
                        open_price=float(row["Open"]),
                        high_price=float(row["High"]),
                        low_price=float(row["Low"]),
                        close_price=float(row["Close"]),
                        adj_close_price=float(adj if pd.notna(adj) else row["Close"]),
                        volume=int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
                        source="yfinance",
                        interval=interval,
                        timestamp_str=dt_val.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    logger.warning("Skipping invalid yfinance bar: %s", exc)
                    continue
                messages.append(message)
            if messages:
                return messages
    except Exception as exc:
        logger.warning("yfinance fetch failed (%s); trying direct Yahoo Finance API.", exc)

    return _fetch_yahoo_chart_http(ticker=ticker, period=period, interval=interval, timeout=timeout)


def _fetch_yahoo_chart_http(
    ticker: str,
    period: str = "3mo",
    interval: str = "1d",
    timeout: int = 15,
) -> List[Dict[str, Any]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={period}&interval={interval}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]
    adj_list = result["indicators"].get("adjclose", [{}])[0].get("adjclose", [])

    messages: List[Dict[str, Any]] = []
    for idx, ts in enumerate(timestamps):
        try:
            close_val = quote["close"][idx]
            adj_val = adj_list[idx] if idx < len(adj_list) and adj_list[idx] is not None else close_val
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            message = build_stock_message(
                symbol=ticker,
                date_str=dt.strftime("%Y-%m-%d"),
                open_price=float(quote["open"][idx]),
                high_price=float(quote["high"][idx]),
                low_price=float(quote["low"][idx]),
                close_price=float(close_val),
                adj_close_price=float(adj_val),
                volume=int(quote["volume"][idx] or 0),
                source="yahoo_chart_api",
                interval=interval,
                timestamp_str=dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        except (IndexError, TypeError, ValueError, OverflowError, OSError) as exc:
            logger.warning("Skipping invalid Yahoo chart bar at %s: %s", ts, exc)
            continue
        messages.append(message)
    return messages


def load_csv_replay_bars(
    csv_path: str = str(RAW_DATA_PATH),
    ticker: str = "NFLX",
    tail_rows: int = 80,
) -> List[Dict[str, Any]]:
    df = pd.read_csv(csv_path).sort_values("Date")
    if tail_rows > 0:
        df = df.tail(tail_rows)

    messages: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        adj = row["Adj Close"] if "Adj Close" in df.columns and pd.notna(row["Adj Close"]) else row["Close"]
        messages.append(
            build_stock_message(
                symbol=ticker,
                date_str=str(row["Date"]),
                open_price=float(row["Open"]),
                high_price=float(row["High"]),
                low_price=float(row["Low"]),
                close_price=float(row["Close"]),
                adj_close_price=float(adj),
                volume=int(row["Volume"]),
                source="csv_replay",
                interval="1d",
            )
        )
    return messages


def _create_kafka_producer(bootstrap_servers: str):
    from kafka import KafkaProducer

    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v, allow_nan=False).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        acks="all",
        retries=3,
    )


def _publish_message(producer, topic: str, msg: Dict[str, Any], dry_run: bool = False) -> None:
    key = msg["symbol"]
    if dry_run:
        print(json.dumps(msg, allow_nan=False))
        return
    future = producer.send(topic, key=key, value=msg)
    future.get(timeout=10)


def run_producer(
    mode: str = "live",
    bootstrap_servers: Optional[str] = None,
    topic: Optional[str] = None,
    ticker: Optional[str] = None,
    poll_interval: Optional[int] = None,
    warmup_days: Optional[int] = None,
    replay_delay: float = 1.0,
    replay_tail: int = 80,
    once: bool = False,
    dry_run: bool = False,
) -> None:
    cfg = get_kafka_config()
    k_cfg = cfg["kafka"]
    p_cfg = cfg["producer"]

    bootstrap_servers = bootstrap_servers or k_cfg["bootstrap_servers"]
    topic = topic or k_cfg["topic"]
    ticker = ticker or p_cfg["ticker"]
    poll_interval = poll_interval if poll_interval is not None else int(p_cfg["poll_interval_seconds"])
    warmup_days = warmup_days if warmup_days is not None else int(p_cfg["warmup_days"])

    producer = None
    if not dry_run:
        ensure_topic(
            bootstrap_servers=bootstrap_servers,
            topic=topic,
            num_partitions=int(k_cfg["num_partitions"]),
            replication_factor=int(k_cfg["replication_factor"]),
        )
        producer = _create_kafka_producer(bootstrap_servers)

    try:
        if mode == "replay":
            bars = load_csv_replay_bars(ticker=ticker, tail_rows=replay_tail)
            logger.info("Replaying %d historical bars to topic '%s' (dry_run=%s).", len(bars), topic, dry_run)
            warmup_slice = bars[:warmup_days]
            stream_slice = bars[warmup_days:]
            for msg in warmup_slice:
                _publish_message(producer, topic, msg, dry_run=dry_run)
            for msg in stream_slice:
                _publish_message(producer, topic, msg, dry_run=dry_run)
                logger.info("Published replay bar %s close=%.2f", msg["date"], msg["close"])
                if not once and replay_delay > 0:
                    time.sleep(replay_delay)
            return

        sent_watermarks: Dict[str, Tuple[float, float, float, float, float, int]] = {}
        initial_sync = True

        while True:
            try:
                bars = fetch_yahoo_finance_bars(
                    ticker=ticker,
                    period=p_cfg.get("history_period", "3mo"),
                    interval=p_cfg.get("interval", "1d"),
                    timeout=int(p_cfg.get("request_timeout_seconds", 15)),
                )
                if not bars:
                    raise RuntimeError("Yahoo Finance returned no valid bars")
                if initial_sync and warmup_days > 0:
                    bars_to_consider = bars[-warmup_days:]
                else:
                    bars_to_consider = bars[-5:]

                for msg in bars_to_consider:
                    fp = (
                        msg["open"], msg["high"], msg["low"],
                        msg["close"], msg["adj_close"], msg["volume"],
                    )
                    if sent_watermarks.get(msg["date"]) == fp:
                        continue
                    _publish_message(producer, topic, msg, dry_run=dry_run)
                    sent_watermarks[msg["date"]] = fp
                    logger.info("Published %s bar %s close=%.2f vol=%d", ticker, msg["date"], msg["close"], msg["volume"])

                initial_sync = False
            except Exception as exc:
                if once:
                    raise
                logger.error("Producer poll error: %s", exc)

            if once:
                break
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        logger.info("Producer stopped by user.")
    finally:
        if producer:
            producer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka real-time Netflix stock producer.")
    parser.add_argument("--mode", choices=["live", "replay"], default="live")
    parser.add_argument("--bootstrap-servers", default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--ticker", default=None)
    parser.add_argument("--poll-interval", type=int, default=None)
    parser.add_argument("--warmup-days", type=int, default=None)
    parser.add_argument("--replay-tail", type=int, default=80)
    parser.add_argument("--replay-delay", type=float, default=1.0)
    parser.add_argument("--once", action="store_true", help="Publish once and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON messages without Kafka")
    args = parser.parse_args()

    run_producer(
        mode=args.mode,
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        ticker=args.ticker,
        poll_interval=args.poll_interval,
        warmup_days=args.warmup_days,
        replay_delay=args.replay_delay,
        replay_tail=args.replay_tail,
        once=args.once,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
