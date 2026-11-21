"""Encoding and checkpoint restoration for residual output-group pruning."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from algorithms.residual_channel_pruning import channel_groups, prune_residual_channels
from algorithms.structured_pruning import repair_genome
from models.paper_mode_dp import load_mode_dp_checkpoint


def genome_layout(model):
    group_sizes, _ = channel_groups(model)
    hidden_sizes = [layer.conv1.out_channels for block in model.residual_blocks for layer in block.layers]
    return group_sizes, hidden_sizes


def split_genome(genome, group_sizes, hidden_sizes):
    sizes = group_sizes + hidden_sizes
    genome = np.asarray(genome)
    if genome.ndim != 1 or len(genome) != sum(sizes) or np.any((genome != 0) & (genome != 1)):
        raise ValueError("Genome must have the expected binary length")
    genome = repair_genome(genome.astype(np.uint8), sizes)
    offsets = np.cumsum([0] + sizes)
    masks = [genome[offsets[i]:offsets[i + 1]] for i in range(len(sizes))]
    return genome, masks[:len(group_sizes)], masks[len(group_sizes):]


def model_from_genome(parent, genome):
    group_sizes, hidden_sizes = genome_layout(parent)
    genome, output_masks, hidden_masks = split_genome(genome, group_sizes, hidden_sizes)
    return prune_residual_channels(parent, output_masks, hidden_masks), genome


def checkpoint_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_group_checkpoint(parent_path, candidate_path, device="cpu"):
    """Reconstruct a pruned candidate only against its matching source model."""
    payload = torch.load(candidate_path, map_location="cpu", weights_only=True)
    if payload["source_sha256"] != checkpoint_sha256(parent_path):
        raise ValueError("Candidate checkpoint belongs to a different parent")
    parent, _ = load_mode_dp_checkpoint(parent_path, "cpu")
    model, genome = model_from_genome(parent, payload["genome"])
    if genome.tolist() != payload["genome"]:
        raise ValueError("Candidate checkpoint contains an invalid empty group")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device), payload
