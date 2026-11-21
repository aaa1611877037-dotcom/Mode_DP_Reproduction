import unittest

import numpy as np

from compare_mode_binarization import one_trial


class BinarizationComparisonTest(unittest.TestCase):
    def test_paired_draws_show_floor_discontinuity_and_nearest_stagnation(self):
        population = np.random.default_rng(14).integers(0, 2, size=(12, 128), dtype=np.uint8)
        for row in population:
            row[0] = 1
        early = one_trial(population, [128], 0, 40, 0.4, 0.1, 123)
        late = one_trial(population, [128], 39, 40, 0.4, 0.1, 123)
        self.assertEqual(early, one_trial(population, [128], 0, 40, 0.4, 0.1, 123))
        self.assertEqual(early["methods"]["floor_clip"], late["methods"]["floor_clip"])
        self.assertEqual(early["methods"]["nearest_clip"]["identical_to_parent"], len(population))
        self.assertEqual(early["methods"]["nearest_clip"]["bits_1_to_0"], 0)
        self.assertGreater(early["methods"]["stochastic_clip"]["bits_0_to_1"], 0)
        self.assertGreater(early["methods"]["stochastic_clip"]["bits_1_to_0"], 0)


if __name__ == "__main__":
    unittest.main()
