import unittest

from compare_candidate_scoring import paired_comparison


class CandidateScoringTest(unittest.TestCase):
    def test_ranking_pareto_pairing_and_cost(self):
        config = {"parent_sha256": "source", "training_seeds": [1, 2], "epochs": 1,
                  "optimizer": "SGD", "batchnorm": "update", "data": "train/val", "rng": "fixed", "timing": "wall"}

        def dataset(lr, values):
            models = [{"name": "large", "genome": [1, 1]}, {"name": "small", "genome": [1, 0]}]
            runs = []
            for name, size in (("large", 100), ("small", 50)):
                for seed in (1, 2):
                    runs.append({"model": name, "training_seed": seed, "flops": size,
                                 "candidate_wall_seconds": 4.0,
                                 "epochs": [{"validation_accuracy": values[name][seed - 1], "validation_loss": 0.3}]})
            return {"status": "complete", "config": {**config, "learning_rate": lr}, "models": models, "runs": runs}

        a = dataset(0.0001, {"large": [0.9, 0.8], "small": [0.7, 0.7]})
        b = dataset(0.01, {"large": [0.5, 0.5], "small": [0.8, 0.8]})
        result = paired_comparison(a, b)
        first, second = result["branches"]
        self.assertEqual(first["candidates"][0]["model"], "large")
        self.assertEqual(second["candidates"][0]["model"], "small")
        self.assertTrue(all(x["pareto_nondominated"] for x in first["candidates"]))
        self.assertFalse(second["candidates"][1]["pareto_nondominated"])
        self.assertEqual(first["candidates"][0]["all_seeds_wall_seconds"], 8.0)
        b["models"][1]["genome"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "genomes differ"):
            paired_comparison(a, b)


if __name__ == "__main__":
    unittest.main()
