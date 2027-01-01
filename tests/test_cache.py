import unittest
from importlib.util import find_spec

from cache_benchmark import ORDERS, compare_pairs, summarize_cache
from cache_head import fold_output_weights


class CacheBenchmarkTest(unittest.TestCase):
    def test_order_is_balanced(self):
        self.assertEqual(ORDERS.count(("original", "cached")), 5)
        self.assertEqual(ORDERS.count(("cached", "original")), 5)

    def test_comparisons_follow_pairs_even_when_cached_runs_first(self):
        traces = [
            {"block": block, "variant": name, "output_ids": [token], "rss_mib": 100,
             "metrics": {"decode_tokens_per_s": rate}}
            for block, name, token, rate in [
                (1, "original", 7, 10), (1, "cached", 7, 20),
                (2, "cached", 3, 30), (2, "original", 2, 40),
            ]
        ]
        pairs = compare_pairs(traces)
        self.assertEqual([p["same_output"] for p in pairs], [True, False])
        self.assertEqual([p["decode_speedup"] for p in pairs], [2, 0.75])
        self.assertEqual(summarize_cache(traces)[1]["decode_tokens_per_s"], 25)
        with self.assertRaises(ValueError):
            compare_pairs(traces[:-1])
        with self.assertRaises(ValueError):
            compare_pairs(traces + traces[:1])

    @unittest.skipUnless(find_spec("onnx"), "Optional ONNX package required")
    def test_conversion_transposes_and_handles_negative_values(self):
        import numpy as np
        from onnx import helper, numpy_helper

        table = "model.embed_tokens.weight_quantized"
        graph = helper.make_graph([
            helper.make_node("Gather", [table, "ids"], ["embeddings"]),
            helper.make_node("Transpose", [table], ["qt"]),
            helper.make_node("DequantizeLinear", ["qt", "scale", "zero"], ["head"]),
            helper.make_node("MatMul", ["hidden", "head"], ["logits"]),
        ], "fixture", [], [], initializer=[
            numpy_helper.from_array(np.array([[0, 2], [4, 6], [8, 10]], np.uint8), table),
            numpy_helper.from_array(np.array(0.5, np.float32), "scale"),
            numpy_helper.from_array(np.array(4, np.uint8), "zero"),
        ])
        self.assertEqual(fold_output_weights(graph), 24)
        self.assertEqual([n.op_type for n in graph.node], ["Gather", "MatMul"])
        self.assertEqual(graph.node[0].input[0], table)
        cached = numpy_helper.to_array(graph.initializer[-1])
        np.testing.assert_array_equal(cached, [[-2, 0, 2], [-1, 1, 3]])
