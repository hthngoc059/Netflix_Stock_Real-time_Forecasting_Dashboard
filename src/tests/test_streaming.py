import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.streaming.alert_system import evaluate_alert_row
from src.streaming.producer import load_csv_replay_bars
from src.streaming.schemas import REQUIRED_MESSAGE_FIELDS, build_stock_message, validate_stock_message

try:
    import pyspark  # noqa: F401
    HAS_SPARK = True
except ImportError:
    HAS_SPARK = False


class TestStreamingSchemasAndAlerts(unittest.TestCase):
    def test_build_and_validate_stock_message(self) -> None:
        msg = build_stock_message(
            symbol="nflx",
            date_str="2026-12-18",
            open_price=59.5,
            high_price=61.2,
            low_price=58.9,
            close_price=60.8,
            adj_close_price=60.8,
            volume=35000000,
        )
        for field in REQUIRED_MESSAGE_FIELDS:
            self.assertIn(field, msg)
        self.assertEqual(msg["symbol"], "NFLX")
        validate_stock_message(msg)

        with self.assertRaises(ValueError):
            build_stock_message("NFLX", "2026-12-18", -1.0, 61.0, 58.0, 60.0, 60.0, 1000)

    def test_csv_replay_bars(self) -> None:
        bars = load_csv_replay_bars(tail_rows=10)
        self.assertEqual(len(bars), 10)
        self.assertEqual(bars[0]["source"], "csv_replay")
        validate_stock_message(bars[-1])

    def test_alert_rules(self) -> None:
        normal = evaluate_alert_row(
            {
                "Close": 100.0,
                "Predicted_Close": 100.5,
                "Predicted_Change_Pct": 0.005,
                "Log_Return": 0.004,
                "Rolling_Volatility_21": 0.02,
                "RSI_14": 55.0,
                "Bollinger_Upper": 105.0,
                "Bollinger_Lower": 95.0,
                "Volume_Ratio_20": 1.1,
                "Return_Lag_1": -0.002,
                "Return_Lag_2": 0.001,
            }
        )
        self.assertFalse(normal["Alert_Triggered"])
        self.assertEqual(normal["Alert_Level"], "NORMAL")

        high = evaluate_alert_row(
            {
                "Close": 110.0,
                "Predicted_Close": 114.0,
                "Predicted_Change_Pct": 0.036,
                "Log_Return": 0.06,
                "Rolling_Volatility_21": 0.02,
                "RSI_14": 76.0,
                "Bollinger_Upper": 108.0,
                "Bollinger_Lower": 95.0,
                "Volume_Ratio_20": 2.5,
                "Return_Lag_1": 0.01,
                "Return_Lag_2": 0.02,
            }
        )
        self.assertTrue(high["Alert_Triggered"])
        self.assertEqual(high["Alert_Level"], "HIGH")
        for expected in ("PREDICTED_SURGE", "ACTUAL_PRICE_SPIKE", "VOLATILITY_ANOMALY", "RSI_OVERBOUGHT", "BOLLINGER_BREAKOUT_UPPER", "VOLUME_SURGE", "CONSECUTIVE_UP_TREND"):
            self.assertIn(expected, high["Alert_Types"])


@unittest.skipUnless(HAS_SPARK, "PySpark is required to run Spark alert tests")
class TestSparkAlerts(unittest.TestCase):
    def test_spark_detect_alerts(self) -> None:
        from pyspark.sql import SparkSession
        from src.streaming.alert_system import detect_alerts

        spark = SparkSession.builder.master("local[1]").appName("TestAlerts").getOrCreate()
        try:
            df = spark.createDataFrame(
                [
                    (110.0, 114.0, 0.036, 0.06, 0.02, 75.0, 108.0, 95.0, 2.4, 0.01, 0.02),
                    (100.0, 100.3, 0.003, 0.002, 0.02, 50.0, 105.0, 95.0, 1.0, -0.01, 0.01),
                ],
                [
                    "Close",
                    "Predicted_Close",
                    "Predicted_Change_Pct",
                    "Log_Return",
                    "Rolling_Volatility_21",
                    "RSI_14",
                    "Bollinger_Upper",
                    "Bollinger_Lower",
                    "Volume_Ratio_20",
                    "Return_Lag_1",
                    "Return_Lag_2",
                ],
            )
            res = detect_alerts(df).collect()
            self.assertTrue(res[0]["Alert_Triggered"])
            self.assertEqual(res[0]["Alert_Level"], "HIGH")
            self.assertFalse(res[1]["Alert_Triggered"])
            self.assertEqual(res[1]["Alert_Level"], "NORMAL")
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
