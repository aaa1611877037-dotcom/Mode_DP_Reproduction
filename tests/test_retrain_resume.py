from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from retrain_group_knee import atomic_write, get_rng_state, restore_rng_state


class RetrainingResumeTest(unittest.TestCase):
    def test_rng_roundtrip_including_loader_generator(self):
        loader = DataLoader(TensorDataset(torch.arange(8)), batch_size=2,
                            shuffle=True, generator=torch.Generator().manual_seed(20))
        random.seed(10)
        np.random.seed(10)
        torch.manual_seed(10)
        state = get_rng_state(loader)

        def draw():
            return (random.random(), float(np.random.random()), torch.rand(3), list(iter(loader)))

        first = draw()
        restore_rng_state(state, loader)
        second = draw()
        self.assertEqual(first[:2], second[:2])
        self.assertTrue(torch.equal(first[2], second[2]))
        self.assertTrue(all(torch.equal(a[0], b[0]) for a, b in zip(first[3], second[3])))

    def test_failed_atomic_write_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "saved.bin"
            target.write_bytes(b"old")

            def fail(path):
                path.write_bytes(b"partial")
                raise RuntimeError("simulated failure")

            with self.assertRaisesRegex(RuntimeError, "simulated"):
                atomic_write(target, fail)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(list(Path(temp).iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
