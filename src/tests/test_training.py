import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.evaluate import compute_directional_accuracy, evaluate_return_predictions
from src.training.time_series_models import _fit_predict_numpy_ar

try:
    import pyspark  # noqa: F401
    HAS_SPARK = True
except ImportError:
    HAS_SPARK = False


class TestEvaluationMetrics(unittest.TestCase):
    def test_directional_accuracy_and_metrics(self) -> None:
        cur = np.array([100.0, 102.0, 101.0, 103.0])
        nxt = np.array([102.0, 101.0, 103.0, 100.0])
        act_ret = np.log(nxt / cur)
        pred_ret = np.array([0.015, -0.008, 0.010, 0.005])  # 3 of 4 directions match

        res = evaluate_return_predictions(cur, nxt, act_ret, pred_ret, model_name="TestModel")
        self.assertEqual(res["n_samples"], 4)
        self.assertAlmostEqual(res["directional_accuracy"], 75.0, places=2)
        self.assertGreater(res["price_rmse"], 0.0)
        self.assertGreater(res["price_mae"], 0.0)
        self.assertAlmostEqual(res["price_mse"], res["price_rmse"] ** 2, delta=0.05)

    def test_compute_directional_accuracy_zero_moves(self) -> None:
        da = compute_directional_accuracy([100.0, 100.0], [100.0, 105.0], [100.0, 102.0])
        self.assertEqual(da, 100.0)

    def test_numpy_ar_fallback(self) -> None:
        rng = np.random.default_rng(42)
        series = rng.normal(0.0, 0.02, size=80)
        in_s, eval_p = _fit_predict_numpy_ar(series[:60], series[60:], lags=5)
        self.assertEqual(len(in_s), 60)
        self.assertEqual(len(eval_p), 20)
        self.assertFalse(np.isnan(eval_p).any())


@unittest.skipUnless(HAS_SPARK, "PySpark is required to run Spark pipeline tests")
class TestSparkTrainingPipeline(unittest.TestCase):
    def test_temporal_split_order(self) -> None:
        from datetime import date, timedelta
        from pyspark.sql import SparkSession
        from src.training.data_prep import temporal_split

        spark = SparkSession.builder.master("local[1]").appName("TestSplit").getOrCreate()
        try:
            start = date(2024, 1, 1)
            rows = [(start + timedelta(days=i), 100.0 + i) for i in range(50)]
            df = spark.createDataFrame(rows, ["Date", "Close"])
            tr, va, te = temporal_split(df, 0.7, 0.15)
            self.assertLess(tr.agg({"Date": "max"}).first()[0], va.agg({"Date": "min"}).first()[0])
            self.assertLess(va.agg({"Date": "max"}).first()[0], te.agg({"Date": "min"}).first()[0])
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
