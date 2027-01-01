import unittest
from collections import Counter

from profile_decode import decode_kernel_us
from thread_scaling import ORDERS, THREADS, summarize_threads


class ThreadScalingTest(unittest.TestCase):
    def test_run_positions_are_balanced(self):
        for order in ORDERS:
            self.assertCountEqual(order, THREADS)
        for position in zip(*ORDERS):
            self.assertEqual(Counter(position), {n: 2 for n in THREADS})

    def test_speedup_and_output_agreement_have_different_references(self):
        traces = [
            {"threads": n, "rss_mib": 500, "output_ids": [int(n == 1)],
             "metrics": {"decode_tokens_per_s": n * rate}}
            for n in THREADS for rate in (10, 20, 90)
        ]
        rows = summarize_threads(traces)
        self.assertEqual([row["decode_speedup"] for row in rows], [1, 2, 4, 8])
        self.assertEqual([row["matching_outputs"] for row in rows], [0, 3, 3, 3])
        self.assertEqual(rows[1]["decode_tokens_per_s"], 40)

    def test_profile_excludes_warmup_prefill_and_enclosing_events(self):
        events = [{"name": "model_run", "ts": t, "dur": 100} for t in (0, 100, 200, 300)]
        for start, duration in [(1, 80), (101, 60), (201, 3), (301, 5)]:
            events.append({"name": "layer_kernel_time", "ts": start, "dur": duration,
                           "args": {"op_name": "MatMul"}})
        self.assertEqual(decode_kernel_us(events, 2), {"layer": 8})
        with self.assertRaises(ValueError):
            decode_kernel_us(events, 4)
