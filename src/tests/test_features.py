import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pyspark
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    HAS_SPARK = True
except ImportError:
    HAS_SPARK = False


@unittest.skipUnless(HAS_SPARK, "PySpark is required to run Spark feature tests")
class TestFeaturePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = (
            SparkSession.builder
            .appName("TestNetflixFeatures")
            .master("local[1]")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        start = date(2024, 1, 1)
        rows = []
        price = 100.0
        for i in range(40):
            price = price * (1.01 if i % 3 != 0 else 0.99)
            rows.append((
                start + timedelta(days=i),
                price * 0.995,
                price * 1.015,
                price * 0.985,
                price,
                price,
                1000000 + i * 10000,
            ))
        cls.sample_df = cls.spark.createDataFrame(
            rows, ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_build_features_schema_and_bounds(self) -> None:
        from src.features.feature_pipeline import build_features

        feat_df = build_features(self.sample_df)
        self.assertEqual(feat_df.count(), 40)

        for col_name in ["SMA_5", "SMA_20", "RSI_14", "STOCH_K_14", "STOCH_D_3", "Bollinger_Upper", "Return_Lag_5"]:
            self.assertIn(col_name, feat_df.columns)

        invalid_bb = feat_df.filter(
            (F.col("Bollinger_Upper") < F.col("Bollinger_Middle"))
            | (F.col("Bollinger_Middle") < F.col("Bollinger_Lower"))
        ).count()
        self.assertEqual(invalid_bb, 0)

        invalid_rsi = feat_df.filter(
            F.col("RSI_14").isNotNull() & ((F.col("RSI_14") < 0) | (F.col("RSI_14") > 100))
        ).count()
        self.assertEqual(invalid_rsi, 0)

    def test_streaming_feature_parity(self) -> None:
        from src.features.feature_pipeline import build_features
        from src.features.run_feature_pipeline import prepare_streaming_features

        batch_df = build_features(self.sample_df)
        hist_df = self.sample_df.orderBy("Date").limit(35)
        new_df = self.sample_df.orderBy(F.desc("Date")).limit(5)

        stream_df, _ = prepare_streaming_features(hist_df, new_df, max_history=40)
        self.assertEqual(stream_df.count(), 5)

        b_last = batch_df.orderBy(F.desc("Date")).first()
        s_last = stream_df.orderBy(F.desc("Date")).first()
        self.assertAlmostEqual(b_last["SMA_20"], s_last["SMA_20"], places=6)
        self.assertAlmostEqual(b_last["RSI_14"], s_last["RSI_14"], places=6)


if __name__ == "__main__":
    unittest.main()
