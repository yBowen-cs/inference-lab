import unittest
from demo import Metrics, summarize


class TimingTest(unittest.TestCase):
    def test_prefill_is_excluded_from_decode(self):
        self.assertEqual(summarize([120, 140, 160, 180, 200]), Metrics(120, 50, 25))

    def test_one_token_has_no_decode_interval(self):
        self.assertEqual(summarize([100]), Metrics(100, None, 10))

    def test_bad_clocks(self):
        for trace in ([], [0], [1, 1], [10, 9], [float("nan")], [float("inf")]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                summarize(trace)
