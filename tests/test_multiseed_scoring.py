import unittest

from algorithms.multiseed_scoring import summarize_seed_scores


class MultiSeedScoringTest(unittest.TestCase):
    def test_mean_sample_deviation_and_representative(self):
        runs = [{"seed": 42, "validation_accuracy": 0.8, "validation_loss": 0.4, "flops": 100, "checkpoint": "a"},
                {"seed": 52, "validation_accuracy": 0.9, "validation_loss": 0.2, "flops": 100, "checkpoint": "b"},
                {"seed": 62, "validation_accuracy": 1.0, "validation_loss": 0.3, "flops": 100, "checkpoint": "c"}]
        result = summarize_seed_scores(runs)
        self.assertAlmostEqual(result["validation_accuracy"], 0.9)
        self.assertAlmostEqual(result["validation_accuracy_sample_std"], 0.1)
        self.assertAlmostEqual(result["validation_loss"], 0.3)
        self.assertEqual((result["representative_seed"], result["checkpoint"]), (52, "b"))

    def test_reject_duplicate_seeds_and_changed_flops(self):
        run = {"seed": 42, "validation_accuracy": 0.8, "validation_loss": 0.4, "flops": 100, "checkpoint": "a"}
        with self.assertRaises(ValueError):
            summarize_seed_scores([run, run])
        with self.assertRaises(ValueError):
            summarize_seed_scores([run, {**run, "seed": 52, "flops": 99}])


if __name__ == "__main__":
    unittest.main()
