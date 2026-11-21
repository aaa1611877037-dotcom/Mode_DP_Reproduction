import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from algorithms.group_genome import checkpoint_sha256, genome_layout, load_group_checkpoint, model_from_genome, split_genome
from algorithms.mode_search import choose_knee, nondominated_fronts, offspring, select, select_parent_offspring
from models.paper_mode_dp import PaperModeDPNet, save_mode_dp_checkpoint


class GroupModeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.parent = PaperModeDPNet(stem_channels=4, block_specs=[
            {"out_channels": 4, "num_layers": 2, "downsample": False},
            {"out_channels": 6, "num_layers": 2, "downsample": True},
        ]).eval()
        self.groups, self.hidden = genome_layout(self.parent)
        self.sizes = self.groups + self.hidden

    def test_group_repair_and_forward(self):
        genome = np.zeros(sum(self.sizes), dtype=np.uint8)
        fixed, groups, hidden = split_genome(genome, self.groups, self.hidden)
        self.assertEqual(int(fixed.sum()), len(self.sizes))
        self.assertTrue(all(mask.sum() == 1 for mask in groups + hidden))
        model, actual = model_from_genome(self.parent, fixed)
        model.eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 32, 32)).shape), (2, 6))
        np.testing.assert_array_equal(fixed, actual)

    def test_selection_and_mutation_preserve_group_validity(self):
        rng = np.random.default_rng(42)
        population = []
        for objectives in ([0.1, 3], [0.2, 2], [0.3, 4], [0.4, 1]):
            genome = (rng.random(sum(self.sizes)) > 0.3).astype(np.uint8)
            genome, _, _ = split_genome(genome, self.groups, self.hidden)
            population.append({"genome": genome, "objectives": objectives})
        self.assertEqual(nondominated_fronts(population)[0], [0, 1, 3])
        self.assertEqual(len(select(population, 3)), 3)
        self.assertIn(choose_knee(population), [0, 1, 3])
        child = offspring(population, 0, 0, 1, 0.4, 0.1, rng, self.sizes)
        fixed, _, _ = split_genome(child, self.groups, self.hidden)
        np.testing.assert_array_equal(child, fixed)
        stochastic = offspring(population, 0, 0, 1, 0.4, 0.1, rng, self.sizes,
                               binarization="stochastic_clip", rounding_rng=np.random.default_rng(10))
        fixed, _, _ = split_genome(stochastic, self.groups, self.hidden)
        np.testing.assert_array_equal(stochastic, fixed)
        with self.assertRaises(ValueError):
            offspring(population, 0, 0, 1, 0.4, 0.1, rng, self.sizes, binarization="stochastic_clip")

    def test_checkpoint_round_trip_and_source_guard(self):
        rng = np.random.default_rng(4)
        genome = (rng.random(sum(self.sizes)) > 0.25).astype(np.uint8)
        model, genome = model_from_genome(self.parent, genome)
        model.eval()
        with tempfile.TemporaryDirectory() as temp:
            parent_path, candidate_path, other_path = [Path(temp) / p for p in ("parent.pth", "candidate.pth", "other.pth")]
            save_mode_dp_checkpoint(self.parent, parent_path)
            torch.save({"source_sha256": checkpoint_sha256(parent_path), "genome": genome.tolist(),
                        "state_dict": model.state_dict()}, candidate_path)
            restored, _ = load_group_checkpoint(parent_path, candidate_path)
            restored.eval()
            x = torch.randn(2, 3, 32, 32)
            with torch.no_grad():
                torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
            save_mode_dp_checkpoint(PaperModeDPNet(stem_channels=2, block_specs=[]), other_path)
            with self.assertRaisesRegex(ValueError, "different parent"):
                load_group_checkpoint(other_path, candidate_path)

    def test_pairwise_dominance_before_global_selection(self):
        parents = [{"name": "p0", "objectives": [0, 2]}, {"name": "p1", "objectives": [2, 0]}]
        children = [{"name": "c0", "objectives": [1, 3]}, {"name": "c1", "objectives": [1, 0]}]
        self.assertEqual([p["name"] for p in select_parent_offspring(parents, children)], ["p0", "c1"])
        with self.assertRaises(ValueError):
            select_parent_offspring(parents, children[:1])

    def test_optional_unique_survivors_and_duplicate_fill(self):
        parents = [{"name": "p0", "genome": [1, 0], "objectives": [0.1, 4]},
                   {"name": "p1", "genome": [0, 1], "objectives": [0.4, 1]}]
        children = [{"name": "c0", "genome": [1, 0], "objectives": [0.1, 4]},
                    {"name": "c1", "genome": [0, 1], "objectives": [0.4, 1]}]
        result = select_parent_offspring(parents, children, prefer_unique=True)
        self.assertEqual(len({tuple(x["genome"]) for x in result}), 2)
        identical_parents = [parents[0], dict(parents[0], name="p2")]
        identical_children = [children[0], dict(children[0], name="c2")]
        result = select_parent_offspring(identical_parents, identical_children, prefer_unique=True)
        self.assertEqual(len(result), 2)
        self.assertEqual(len({tuple(x["genome"]) for x in result}), 1)


if __name__ == "__main__":
    unittest.main()
