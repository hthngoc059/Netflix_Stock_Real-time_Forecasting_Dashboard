

import unittest

from src.streaming.schemas import (
    REQUIRED_MESSAGE_FIELDS,
    validate_stock_message,
)


class TestKafkaProducerContract(unittest.TestCase):
    def _valid_message(self):
        return {
            "Ticker": "NFLX",
            "Date": "2022-02-04",
            "Open": 407.31,
            "High": 412.77,
            "Low": 396.64,
            "Close": 410.17,
            "Adj Close": 410.17,
            "Volume": 7782400,
            "Event_Time": "2022-02-04T21:00:00Z",
            "Source": "test",
        }

    def test_message_contains_required_fields(self):
        msg = self._valid_message()
        self.assertEqual(msg["Ticker"], "NFLX")
        self.assertEqual(set(REQUIRED_MESSAGE_FIELDS), set(msg))
        validate_stock_message(msg)

    def test_missing_field_is_rejected(self):
        msg = self._valid_message()
        del msg["Close"]
        with self.assertRaises(ValueError):
            validate_stock_message(msg)

    def test_invalid_price_is_rejected(self):
        msg = self._valid_message()
        msg["Open"] = -1.0
        with self.assertRaises(ValueError):
            validate_stock_message(msg)

    def test_negative_volume_is_rejected(self):
        msg = self._valid_message()
        msg["Volume"] = -100
        with self.assertRaises(ValueError):
            validate_stock_message(msg)

    def test_invalid_date_format_is_rejected(self):
        msg = self._valid_message()
        msg["Date"] = "04/02/2022"
        with self.assertRaises(ValueError):
            validate_stock_message(msg)


if __name__ == "__main__":
    unittest.main()