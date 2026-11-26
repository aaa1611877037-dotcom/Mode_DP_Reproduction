import unittest

from compare_parent_pruned_test import paired_counts


class PairedCountsTest(unittest.TestCase):
    def test_correctness_transitions(self):
        labels = [0, 1, 2, 0, 1]
        parent = [0, 1, 0, 2, 0]
        pruned = [0, 2, 2, 1, 0]
        self.assertEqual(paired_counts(labels, parent, pruned),
                         {"both_correct": 1, "parent_only_correct": 1, "pruned_only_correct": 1,
                          "both_incorrect": 2, "prediction_changes": 3})

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            paired_counts([1], [], [1])


if __name__ == "__main__":
    unittest.main()
