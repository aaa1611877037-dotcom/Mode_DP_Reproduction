import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from retrain_group_knee import get_rng_state, restore_rng_state
from validate_group_knee_independent import main, evaluate_without_advancing_rng


class IndependentKneeTest(unittest.TestCase):
    def test_rejects_search_seed_reuse_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            search = root / "search"
            search.mkdir()
            (search / "config.json").write_text(json.dumps({"evaluation_seeds_resolved": [42, 52, 62]}), encoding="utf-8")
            (search / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
            output = root / "output"
            with patch.object(sys, "argv", ["verify", "--search-dir", str(search), "--output-dir", str(output), "--seeds", "42", "72"]):
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    main()
            self.assertFalse(output.exists())

    def test_intermediate_validation_preserves_training_rng(self):
        loader = DataLoader(TensorDataset(torch.arange(8)), shuffle=True, batch_size=2,
                            generator=torch.Generator().manual_seed(42))
        random.seed(72)
        np.random.seed(72)
        torch.manual_seed(72)
        initial = get_rng_state(loader)

        def draw():
            return (random.random(), float(np.random.random()), torch.rand(3), next(iter(loader))[0])

        expected = draw()
        restore_rng_state(initial, loader)
        with patch("validate_group_knee_independent.evaluate", side_effect=lambda *args: (draw(), 0.5)):
            evaluate_without_advancing_rng(None, None, None, loader)
        actual = draw()
        self.assertEqual(expected[:2], actual[:2])
        self.assertTrue(torch.equal(expected[2], actual[2]))
        self.assertTrue(torch.equal(expected[3], actual[3]))


if __name__ == "__main__":
    unittest.main()
