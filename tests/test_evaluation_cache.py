import unittest

import numpy as np

from algorithms.evaluation_cache import EvaluationCache


class EvaluationCacheTest(unittest.TestCase):
    def test_alias_preserves_evaluation_and_does_not_mutate_original(self):
        cache = EvaluationCache()
        original = {"name": "g000_i000", "parent_name": None, "genome": [1, 0],
                    "objectives": [0.1, 200], "checkpoint": "original.pth", "history": [{"epoch": 1}]}
        cache.remember(np.array([1, 0]), original)
        alias = cache.alias([1, 0], "g001_i002", "g000_i002")
        self.assertEqual(alias["cached_from"], "g000_i000")
        self.assertEqual(alias["checkpoint"], "original.pth")
        self.assertEqual(alias["objectives"], [0.1, 200])
        alias["history"][0]["epoch"] = 99
        self.assertEqual(original["history"][0]["epoch"], 1)
        self.assertEqual(cache.alias([1, 0], "x", None)["history"][0]["epoch"], 1)
        self.assertIsNone(cache.alias([0, 1], "x", None))
        with self.assertRaises(ValueError):
            cache.alias([2, 0], "x", None)


if __name__ == "__main__":
    unittest.main()
