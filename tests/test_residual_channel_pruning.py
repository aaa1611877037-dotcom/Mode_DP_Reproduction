import unittest

import numpy as np
import torch

from algorithms.residual_channel_pruning import channel_groups, prune_residual_channels
from models.paper_mode_dp import PaperModeDPNet


class ChannelPruningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = PaperModeDPNet(stem_channels=4, block_specs=[
            {"out_channels": 4, "num_layers": 2, "downsample": False},
            {"out_channels": 6, "num_layers": 2, "downsample": True},
            {"out_channels": 6, "num_layers": 1, "downsample": False},
        ]).eval()
        self.layers = [layer for block in self.model.residual_blocks for layer in block.layers]
        self.sizes, self.edges = channel_groups(self.model)
        self.inputs = torch.randn(2, 3, 32, 32)

    def test_all_channels_preserve_output(self):
        groups = [np.ones(size, dtype=np.uint8) for size in self.sizes]
        hidden = [np.ones(layer.conv1.out_channels, dtype=np.uint8) for layer in self.layers]
        compact = prune_residual_channels(self.model, groups, hidden).eval()
        with torch.no_grad():
            torch.testing.assert_close(compact(self.inputs), self.model(self.inputs), rtol=0, atol=0)

    def test_compact_matches_explicit_masks_across_shortcuts(self):
        groups = [np.array([1, 0, 1, 1]), np.array([0, 1, 1, 0, 1, 1])]
        hidden = [np.array([1 if i % 2 == 0 else 0 for i in range(layer.conv1.out_channels)]) for layer in self.layers]
        compact = prune_residual_channels(self.model, groups, hidden).eval()
        self.assertLess(sum(p.numel() for p in compact.parameters()), sum(p.numel() for p in self.model.parameters()))

        handles = []

        def mask_hook(mask):
            mask_tensor = torch.tensor(mask, dtype=torch.float32).view(1, -1, 1, 1)
            return lambda module, inputs, output: output * mask_tensor.to(output)

        handles.append(self.model.stem.register_forward_hook(mask_hook(groups[0])))
        for layer, (_, output_group), mask in zip(self.layers, self.edges, hidden):
            handles.append(layer.bn1.register_forward_hook(mask_hook(mask)))
            handles.append(layer.register_forward_hook(mask_hook(groups[output_group])))
        try:
            with torch.no_grad():
                torch.testing.assert_close(compact(self.inputs), self.model(self.inputs), rtol=1e-5, atol=1e-6)
        finally:
            for handle in handles:
                handle.remove()

    def test_reject_empty_output_group(self):
        groups = [np.ones(size, dtype=np.uint8) for size in self.sizes]
        groups[0][:] = 0
        hidden = [np.ones(layer.conv1.out_channels, dtype=np.uint8) for layer in self.layers]
        with self.assertRaises(ValueError):
            prune_residual_channels(self.model, groups, hidden)


if __name__ == "__main__":
    unittest.main()
