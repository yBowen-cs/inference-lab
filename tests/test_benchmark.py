import unittest

from benchmark import build_prompts, medians, run_order


class BenchmarkTest(unittest.TestCase):
    def test_wrong_token_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected 512"):
            build_prompts(lambda text: [1] * 16)

    def test_each_pair_has_both_lengths_and_balanced_order(self):
        order = list(run_order())
        self.assertEqual(len(order), 20)
        for pair in range(1, 11):
            lengths = [n for index, n in order if index == pair]
            self.assertEqual(lengths, [16, 512] if pair % 2 else [512, 16])

    def test_medians_use_per_request_metrics_within_each_length(self):
        traces = [
            {"prompt_tokens": length, "metrics": {"ttft_ms": ttft, "decode_tokens_per_s": rate}}
            for length, ttft, rate in [(16, 1, 7), (512, 30, 4), (16, 100, 2), (16, 3, 9)]
        ]
        short, long = medians(traces)
        self.assertEqual(short["ttft_ms"], 3)
        self.assertEqual(short["decode_tokens_per_s"], 7)
        self.assertEqual(long["ttft_ms"], 30)
