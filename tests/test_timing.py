import unittest
from unittest.mock import patch

from timing import record


class RecordTest(unittest.TestCase):
    def test_cumulative_ms_after_each_token(self):
        now_ns = 1_000_000_000
        durations_ns = iter([12_500_000, 3_000_000, 2_250_000])

        def next_token():
            nonlocal now_ns
            now_ns += next(durations_ns)
            return 42

        with patch("timing.perf_counter_ns", lambda: now_ns):
            self.assertEqual(record(next_token, 3), [12.5, 15.5, 17.75])
