import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src.streaming import producer
from src.utils.config_loader import (
    PROJECT_ROOT,
    load_kafka_config,
    load_model_and_alert_config,
    load_spark_config,
    resolve_project_path,
)


class TestStreamingProducer(unittest.TestCase):
    def test_build_stock_message_schema(self):
        row = {
            "Date": "2026-12-26",
            "Open": 89.5,
            "High": 91.2,
            "Low": 88.9,
            "Close": 90.75,
            "Adj Close": 90.75,
            "Volume": 12450000,
        }
        msg = producer.build_stock_message("NFLX", row, "yfinance_live")

        expected_keys = {
            "Ticker", "Date", "Open", "High", "Low",
            "Close", "Adj Close", "Volume", "Event_Time", "Source",
        }
        self.assertEqual(set(msg.keys()), expected_keys)
        self.assertEqual(msg["Ticker"], "NFLX")
        self.assertEqual(msg["Date"], "2026-12-26")
        self.assertIsInstance(msg["Volume"], int)
        self.assertTrue(msg["Event_Time"].endswith("Z"))

    def test_normalize_ohlcv_handles_multiindex_and_dedups(self):
        idx = pd.to_datetime(["2026-12-24", "2026-12-25", "2026-12-25"])
        cols = pd.MultiIndex.from_tuples([
            ("Open", "NFLX"),
            ("High", "NFLX"),
            ("Low", "NFLX"),
            ("Close", "NFLX"),
            ("Volume", "NFLX"),
        ])
        raw = pd.DataFrame(
            [
                [88.0, 89.0, 87.5, 88.5, 1000000],
                [89.0, 90.0, 88.0, 89.5, 1100000],
                [89.0, 91.0, 88.0, 90.5, 1200000],
            ],
            index=idx,
            columns=cols,
        )
        raw.index.name = "Date"

        normalized = producer.normalize_ohlcv_dataframe(raw)
        self.assertEqual(len(normalized), 2)
        self.assertEqual(list(normalized["Date"]), ["2026-12-24", "2026-12-25"])
        self.assertAlmostEqual(float(normalized.iloc[-1]["Close"]), 90.5)
        self.assertAlmostEqual(float(normalized.iloc[-1]["Adj Close"]), 90.5)

    def test_load_csv_fallback_reads_nflx_csv(self):
        csv_path = PROJECT_ROOT / "data" / "raw" / "NFLX.csv"
        df = producer.load_csv_fallback(csv_path, tail_rows=50)
        self.assertEqual(len(df), 50)
        self.assertEqual(list(df.columns), ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
        self.assertTrue(df["Date"].is_monotonic_increasing)

    def test_fetch_yfinance_history_mocked(self):
        sample = pd.DataFrame(
            {
                "Open": [60.0, 61.0],
                "High": [62.0, 63.0],
                "Low": [59.0, 60.5],
                "Close": [61.5, 62.5],
                "Adj Close": [61.5, 62.5],
                "Volume": [5000000, 6000000],
            },
            index=pd.to_datetime(["2026-12-10", "2026-12-11"]),
        )
        sample.index.name = "Date"

        mock_ticker = MagicMock()
        mock_ticker.history.return_value = sample
        mock_yf = MagicMock()
        mock_yf.Ticker.return_value = mock_ticker

        with patch.object(producer, "yf", mock_yf):
            result = producer.fetch_yfinance_history("NFLX", period="5d")

        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[-1]["Date"], "2026-12-11")

    def test_config_loaders_resolve_paths(self):
        kafka_cfg = load_kafka_config()
        spark_cfg = load_spark_config()
        model_cfg = load_model_and_alert_config()

        self.assertEqual(kafka_cfg["topic"], "nflx-stock-stream")
        self.assertEqual(spark_cfg["shuffle_partitions"], 8)
        self.assertTrue(Path(model_cfg["model"]["metadata_path"]).exists())
        self.assertEqual(
            resolve_project_path("/app/models/model_metadata.json"),
            PROJECT_ROOT / "models" / "model_metadata.json",
        )


if __name__ == "__main__":
    unittest.main()
