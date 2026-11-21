"""Physical channel pruning with residual identity and projection dependencies.

Output channels shared through identity shortcuts use one common mask. A
projection shortcut starts a new output group; its conv/BN and the residual
branch conv2/BN are sliced with the same output mask. Intermediate conv1
channels have independent masks. Reconstruct from the original architecture
and both masks before loading a pruned state dictionary.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


def channel_groups(model):
    """Return output-group widths and (input group, output group) per layer."""
    sizes = [model.stem[0].out_channels]
    edges = []
    group = 0
    for block in model.residual_blocks:
        for layer in block.layers:
            input_group = group
            if not isinstance(layer.shortcut, nn.Identity):
                if not isinstance(layer.shortcut, nn.Sequential) or len(layer.shortcut) != 2:
                    raise ValueError("Unsupported shortcut structure")
                sizes.append(layer.conv2.out_channels)
                group = len(sizes) - 1
            elif layer.conv2.out_channels != sizes[group]:
                raise ValueError("Identity shortcut has incompatible channel width")
            edges.append((input_group, group))
    return sizes, edges


def indices(mask, size):
    mask = np.asarray(mask)
    if mask.ndim != 1 or len(mask) != size or not np.all((mask == 0) | (mask == 1)) or not mask.any():
        raise ValueError("Every channel group requires a binary mask with at least one active channel")
    return torch.from_numpy(np.flatnonzero(mask)).long()


def sliced_conv(conv, out_idx, in_idx):
    if conv.groups != 1:
        raise ValueError("Grouped convolutions are not supported")
    result = nn.Conv2d(len(in_idx), len(out_idx), conv.kernel_size, conv.stride, conv.padding,
                       conv.dilation, 1, conv.bias is not None, conv.padding_mode,
                       device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        result.weight.copy_(conv.weight.index_select(0, out_idx).index_select(1, in_idx))
        if conv.bias is not None:
            result.bias.copy_(conv.bias.index_select(0, out_idx))
    return result


def sliced_bn(bn, idx):
    if not bn.affine or not bn.track_running_stats:
        raise ValueError("BatchNorm must have affine parameters and running statistics")
    result = nn.BatchNorm2d(len(idx), eps=bn.eps, momentum=bn.momentum, affine=True,
                            track_running_stats=True, device=bn.weight.device, dtype=bn.weight.dtype)
    with torch.no_grad():
        result.weight.copy_(bn.weight.index_select(0, idx))
        result.bias.copy_(bn.bias.index_select(0, idx))
        result.running_mean.copy_(bn.running_mean.index_select(0, idx))
        result.running_var.copy_(bn.running_var.index_select(0, idx))
        result.num_batches_tracked.copy_(bn.num_batches_tracked)
    return result


def prune_residual_channels(parent, group_masks, hidden_masks):
    """Slice stem, all residual convolutions/BNs, projections and classifier."""
    model = copy.deepcopy(parent).cpu()
    sizes, edges = channel_groups(model)
    layers = [layer for block in model.residual_blocks for layer in block.layers]
    if len(group_masks) != len(sizes) or len(hidden_masks) != len(layers):
        raise ValueError("Incorrect number of output-group or intermediate masks")
    selected = [indices(mask, size) for mask, size in zip(group_masks, sizes)]
    hidden = [indices(mask, layer.conv1.out_channels) for mask, layer in zip(hidden_masks, layers)]
    model.stem[0] = sliced_conv(model.stem[0], selected[0], torch.arange(3))
    model.stem[1] = sliced_bn(model.stem[1], selected[0])
    for layer, (input_group, output_group), h in zip(layers, edges, hidden):
        input_idx, output_idx = selected[input_group], selected[output_group]
        layer.conv1 = sliced_conv(layer.conv1, h, input_idx)
        layer.bn1 = sliced_bn(layer.bn1, h)
        layer.conv2 = sliced_conv(layer.conv2, output_idx, h)
        layer.bn2 = sliced_bn(layer.bn2, output_idx)
        if not isinstance(layer.shortcut, nn.Identity):
            layer.shortcut[0] = sliced_conv(layer.shortcut[0], output_idx, input_idx)
            layer.shortcut[1] = sliced_bn(layer.shortcut[1], output_idx)
    final_idx = selected[edges[-1][1]] if edges else selected[0]
    old = model.classifier
    replacement = nn.Linear(len(final_idx), old.out_features, bias=old.bias is not None,
                            device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        replacement.weight.copy_(old.weight.index_select(1, final_idx))
        if old.bias is not None:
            replacement.bias.copy_(old.bias)
    model.classifier = replacement
    model.feature_channels = len(final_idx)
    return model
