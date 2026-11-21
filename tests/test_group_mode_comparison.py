import json
from pathlib import Path
import tempfile
import unittest

from run_group_mode_comparison import metrics


class ComparisonMetricsTest(unittest.TestCase):
    def test_counts_flips_duplicates_and_final_diversity(self):
        parent = {"name": "p", "parent_name": None, "genome": [1, 0],
                  "validation_accuracy": 0.8, "objectives": [0.2, 100], "checkpoint": "p.pth"}
        child = {"name": "c", "parent_name": "p", "genome": [0, 1],
                 "validation_accuracy": 0.9, "objectives": [0.1, 80], "checkpoint": "c.pth"}
        duplicate = {"name": "d", "parent_name": "c", "genome": [0, 1],
                     "validation_accuracy": 0.9, "objectives": [0.1, 80], "checkpoint": "d.pth"}
        summary = {"status": "complete", "selected_knee": "c", "pareto_front": ["c"],
                   "population": [parent, child, duplicate]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (path / "evaluations.json").write_text(json.dumps([parent, child, duplicate]), encoding="utf-8")
            result = metrics(path)
        self.assertEqual(result["bits_0_to_1"], 1)
        self.assertEqual(result["bits_1_to_0"], 1)
        self.assertEqual(result["children_identical_to_parent"], 1)
        self.assertEqual(result["final_unique_genomes"], 2)
        self.assertAlmostEqual(result["final_mean_pairwise_hamming_fraction"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
