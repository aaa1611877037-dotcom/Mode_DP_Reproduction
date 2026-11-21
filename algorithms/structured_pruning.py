"""Physically prune intermediate channels in PaperModeDPNet residual layers.

This first implementation searches conv1 channels only.  It leaves residual
output/shortcut channels unchanged, so it is a restricted search space, not
the paper's full-network pruning.  A gene removes one conv1 filter together
with its BatchNorm channel and the corresponding conv2 input channel.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


def residual_layers(model):
    return [layer for block in model.residual_blocks for layer in block.layers]


def gene_sizes(model):
    return [layer.conv1.out_channels for layer in residual_layers(model)]


def repair_genome(genome, sizes):
    """Clamp to binary and guarantee at least one channel per residual layer."""
    genome = np.asarray(genome, dtype=np.uint8).copy()
    if genome.ndim != 1 or len(genome) != sum(sizes) or np.any(genome > 1):
        raise ValueError("Genome must contain one binary gene per conv1 channel")
    start = 0
    for size in sizes:
        if not genome[start:start + size].any():
            genome[start] = 1
        start += size
    return genome


def prune_model(parent, genome):
    """Return an independent compact model with inherited sliced weights."""
    sizes = gene_sizes(parent)
    genome = repair_genome(genome, sizes)
    model = copy.deepcopy(parent).cpu()
    start = 0
    for layer, size in zip(residual_layers(model), sizes):
        selected = torch.from_numpy(np.flatnonzero(genome[start:start + size])).long()
        start += size
        old_conv1, old_bn, old_conv2 = layer.conv1, layer.bn1, layer.conv2
        new_conv1 = nn.Conv2d(old_conv1.in_channels, len(selected), old_conv1.kernel_size,
                              old_conv1.stride, old_conv1.padding, old_conv1.dilation,
                              old_conv1.groups, old_conv1.bias is not None, old_conv1.padding_mode)
        new_bn = nn.BatchNorm2d(len(selected), old_bn.eps, old_bn.momentum,
                                old_bn.affine, old_bn.track_running_stats)
        new_conv2 = nn.Conv2d(len(selected), old_conv2.out_channels, old_conv2.kernel_size,
                              old_conv2.stride, old_conv2.padding, old_conv2.dilation,
                              old_conv2.groups, old_conv2.bias is not None, old_conv2.padding_mode)
        with torch.no_grad():
            new_conv1.weight.copy_(old_conv1.weight[selected])
            if old_conv1.bias is not None:
                new_conv1.bias.copy_(old_conv1.bias[selected])
            if old_bn.affine:
                new_bn.weight.copy_(old_bn.weight[selected])
                new_bn.bias.copy_(old_bn.bias[selected])
            if old_bn.track_running_stats:
                new_bn.running_mean.copy_(old_bn.running_mean[selected])
                new_bn.running_var.copy_(old_bn.running_var[selected])
                new_bn.num_batches_tracked.copy_(old_bn.num_batches_tracked)
            new_conv2.weight.copy_(old_conv2.weight[:, selected])
            if old_conv2.bias is not None:
                new_conv2.bias.copy_(old_conv2.bias)
        layer.conv1, layer.bn1, layer.conv2 = new_conv1, new_bn, new_conv2
    return model
