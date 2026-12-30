import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dashboard.data_loader import (
    load_evaluation_summary,
    load_historical_prices,
    load_model_metadata,
    read_spark_json_dir,
    read_spark_parquet_dir,
)


class TestDashboardLoader(unittest.TestCase):
    def test_load_model_metadata(self):
        meta = load_model_metadata()
        self.assertEqual(meta["model_name"], "Tuned Linear Regression")
        self.assertEqual(meta["feature_count"], 34)
        self.assertEqual(len(meta["features"]), 34)

    def test_load_evaluation_summary_from_member2_outputs(self):
        summary = load_evaluation_summary()
        self.assertFalse(summary["final_test_metrics"].empty)
        self.assertFalse(summary["final_test_predictions"].empty)
        self.assertFalse(summary["backtesting_results"].empty)
        self.assertFalse(summary["ensemble_hybrid_results"].empty)
        self.assertFalse(summary["exp_a_comparison"].empty)
        self.assertIn("Actual_Next_Close", summary["final_test_predictions"].columns)
        self.assertIn("Predicted_Next_Close", summary["final_test_predictions"].columns)

    def test_load_historical_prices(self):
        hist = load_historical_prices()
        self.assertEqual(len(hist), 1009)
        self.assertTrue(hist["Date"].is_monotonic_increasing)

    def test_read_spark_parquet_and_json_dirs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            df = pd.DataFrame([{"Date": "2026-12-26", "Close": 61.89, "Alert_Flag": True}])

            pq_dir = tmp / "pq"
            pq_dir.mkdir()
            df.to_parquet(pq_dir / "part-00000.parquet", index=False)
            (pq_dir / "_SUCCESS").write_text("", encoding="utf-8")

            js_dir = tmp / "js"
            js_dir.mkdir()
            (js_dir / "part-00000.json").write_text(json.dumps(df.iloc[0].to_dict()) + "\n", encoding="utf-8")

            loaded_pq = read_spark_parquet_dir(pq_dir)
            loaded_js = read_spark_json_dir(js_dir)
            self.assertEqual(len(loaded_pq), 1)
            self.assertEqual(len(loaded_js), 1)
            self.assertAlmostEqual(float(loaded_pq.iloc[0]["Close"]), 61.89)
            self.assertAlmostEqual(float(loaded_js.iloc[0]["Close"]), 61.89)


if __name__ == "__main__":
    unittest.main()
