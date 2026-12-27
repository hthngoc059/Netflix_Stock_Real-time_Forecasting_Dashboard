import unittest

from src.streaming.alert_system import evaluate_alert_rules


class TestAlertSystem(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "return_pct_threshold": 0.025,
            "predicted_move_pct_threshold": 0.015,
            "volatility_threshold": 0.035,
            "volatility_ratio_threshold": 1.5,
            "rsi_overbought": 70.0,
            "rsi_oversold": 30.0,
            "volume_spike_ratio": 2.0,
            "reversal_min_return": 0.005,
            "reversal_min_pred": 0.001,
        }

    def test_normal_market_triggers_no_alert(self):
        row = {
            "Log_Return": 0.004,
            "Predicted_Change_Pct": 0.3,
            "prediction": 0.003,
            "Close": 100.0,
            "Bollinger_Upper": 105.0,
            "Bollinger_Lower": 95.0,
            "RSI_14": 55.0,
            "Volume_Ratio_20": 1.1,
            "Rolling_Volatility_5": 0.015,
            "Rolling_Volatility_21": 0.016,
        }
        res = evaluate_alert_rules(row, self.cfg)
        self.assertFalse(res["Alert_Flag"])
        self.assertEqual(res["Alert_Severity"], "NONE")
        self.assertEqual(res["Alert_Types"], "")

    def test_medium_alert_on_rsi_and_reversal(self):
        row = {
            "Log_Return": 0.010,
            "Predicted_Change_Pct": -0.4,
            "prediction": -0.004,
            "Close": 102.0,
            "Bollinger_Upper": 105.0,
            "Bollinger_Lower": 95.0,
            "RSI_14": 74.5,
            "Volume_Ratio_20": 1.2,
            "Rolling_Volatility_5": 0.015,
            "Rolling_Volatility_21": 0.016,
        }
        res = evaluate_alert_rules(row, self.cfg)
        self.assertTrue(res["Alert_Flag"])
        self.assertEqual(res["Alert_Severity"], "MEDIUM")
        self.assertIn("TREND_REVERSAL", res["Alert_Types"])
        self.assertIn("RSI_EXTREME", res["Alert_Types"])

    def test_high_alert_on_breakout_and_volume(self):
        row = {
            "Log_Return": -0.042,
            "Predicted_Change_Pct": -2.1,
            "prediction": -0.0212,
            "Close": 92.0,
            "Bollinger_Upper": 105.0,
            "Bollinger_Lower": 94.0,
            "RSI_14": 25.0,
            "Volume_Ratio_20": 2.6,
            "Rolling_Volatility_5": 0.045,
            "Rolling_Volatility_21": 0.020,
        }
        res = evaluate_alert_rules(row, self.cfg)
        self.assertTrue(res["Alert_Flag"])
        self.assertEqual(res["Alert_Severity"], "HIGH")
        for expected in [
            "SIGNIFICANT_PRICE_MOVE",
            "FORECAST_LARGE_MOVE",
            "BOLLINGER_BREAKOUT",
            "RSI_EXTREME",
            "VOLUME_ANOMALY",
            "VOLATILITY_SPIKE",
        ]:
            self.assertIn(expected, res["Alert_Types"])


if __name__ == "__main__":
    unittest.main()
