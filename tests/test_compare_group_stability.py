import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from compare_group_stability import main


class GroupStabilityComparisonTest(unittest.TestCase):
    def test_paired_statistics_and_mismatched_masks(self):
        config = {"parent_sha256": "same", "training_seeds": [1, 2], "epochs": 2,
                  "optimizer": "sgd", "batchnorm": "update", "data": "train/val", "rng": "seeded"}

        def dataset(lr, values):
            return {"status": "complete", "config": {**config, "learning_rate": lr},
                    "models": [{"name": "fixed", "genome": [1, 0]}],
                    "runs": [{"model": "fixed", "training_seed": seed, "flops": 100,
                              "validation_before": {"accuracy": 0.5},
                              "epochs": [{"validation_accuracy": x} for x in epochs]}
                             for seed, epochs in zip([1, 2], values)]}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline, comparison = root / "a.json", root / "b.json"
            baseline.write_text(json.dumps(dataset(0.001, [[0.5, 0.6], [0.5, 0.8]])), encoding="utf-8")
            changed = dataset(0.0001, [[0.7, 0.8], [0.8, 0.9]])
            comparison.write_text(json.dumps(changed), encoding="utf-8")
            output = root / "results"
            with patch.object(sys, "argv", ["compare", "--baseline", str(baseline), "--comparison", str(comparison), "--output-dir", str(output)]):
                main()
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["results"][0]["final_accuracy"]["mean"], 0.7)
            self.assertAlmostEqual(result["results"][1]["final_accuracy"]["mean"], 0.85)
            self.assertAlmostEqual(result["paired"][0]["final_accuracy_comparison_minus_baseline"]["mean"], 0.15)
            changed["models"][0]["genome"] = [0, 1]
            comparison.write_text(json.dumps(changed), encoding="utf-8")
            with patch.object(sys, "argv", ["compare", "--baseline", str(baseline), "--comparison", str(comparison), "--output-dir", str(root / "bad")]):
                with self.assertRaisesRegex(ValueError, "masks differ"):
                    main()


if __name__ == "__main__":
    unittest.main()
