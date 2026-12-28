import unittest

from src.streaming.producer import load_csv_replay_bars
from src.streaming.schemas import REQUIRED_MESSAGE_FIELDS, build_stock_message, validate_stock_message


class TestKafkaProducerContract(unittest.TestCase):
    def test_message_contains_required_fields(self):
        message = build_stock_message(
            symbol="nflx",
            date_str="2022-02-04",
            open_price=407.31,
            high_price=412.77,
            low_price=396.64,
            close_price=410.17,
            adj_close_price=410.17,
            volume=7782400,
            source="test",
        )

        self.assertEqual(message["symbol"], "NFLX")
        self.assertEqual(set(REQUIRED_MESSAGE_FIELDS), set(message))
        validate_stock_message(message)

    def test_csv_replay_produces_valid_messages(self):
        messages = load_csv_replay_bars(tail_rows=3)

        self.assertEqual(len(messages), 3)
        for message in messages:
            self.assertEqual(message["source"], "csv_replay")
            validate_stock_message(message)

    def test_invalid_price_is_rejected(self):
        with self.assertRaises(ValueError):
            build_stock_message(
                symbol="NFLX",
                date_str="2022-02-04",
                open_price=-1.0,
                high_price=412.77,
                low_price=396.64,
                close_price=410.17,
                adj_close_price=410.17,
                volume=7782400,
            )


if __name__ == "__main__":
    unittest.main()
