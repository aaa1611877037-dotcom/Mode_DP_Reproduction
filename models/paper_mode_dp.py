"""Paper-aligned residual network used by the new MODE-DP experiment path.

This module is intentionally separate from :mod:`dynamic_resnet50`.  The
previous experiment path appends fixed two-layer, 64-channel blocks after a
ResNet-50 backbone.  In contrast, the paper describes a network constructed
from residual *blocks*, where each newly added block independently samples its
number of residual layers, filter count, and downsampling flag.

The paper does not disclose the complete initial-network topology.  The
default four-block initial topology is therefore an explicit, serialised
assumption rather than a claim that the authors' unpublished architecture has
been recovered exactly.
"""

from copy import deepcopy

import torch
import torch.nn as nn


DEFAULT_INITIAL_BLOCKS = (
    {"out_channels": 32, "num_layers": 4, "downsample": False},
    {"out_channels": 32, "num_layers": 4, "downsample": True},
    {"out_channels": 32, "num_layers": 4, "downsample": True},
    {"out_channels": 32, "num_layers": 4, "downsample": True},
)


def normalize_block_spec(spec):
    """Validate and normalize one residual-block architecture specification."""
    required = {"out_channels", "num_layers", "downsample"}
    missing = required.difference(spec)
    if missing:
        raise ValueError(f"Residual-block spec misses fields: {sorted(missing)}")

    out_channels = int(spec["out_channels"])
    num_layers = int(spec["num_layers"])
    if out_channels <= 0:
        raise ValueError("out_channels must be positive")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    return {
        "out_channels": out_channels,
        "num_layers": num_layers,
        "downsample": bool(spec["downsample"]),
    }


class ResidualLayer(nn.Module):
    """Two 3x3 convolutional layers with the paper's residual shortcut."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        output = self.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))
        return self.relu(output + identity)


class ResidualBlock(nn.Module):
    """A stack of 4--12 residual layers with a block-level transition."""

    def __init__(self, in_channels, out_channels, num_layers, downsample):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("A residual block must contain at least one layer")

        first_stride = 2 if downsample else 1
        layers = [
            ResidualLayer(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=first_stride,
            )
        ]
        layers.extend(
            ResidualLayer(out_channels, out_channels)
            for _ in range(num_layers - 1)
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class PaperModeDPNet(nn.Module):
    """Residual-block DNN for the paper-aligned MODE-DP experiment.

    The stem and the four initial residual blocks are fixed assumptions.  Added
    blocks are supplied through ``block_specs`` and are fully serialized in
    checkpoints, which makes a selected architecture reproducible.
    """

    def __init__(
        self,
        num_classes=6,
        stem_channels=32,
        block_specs=None,
    ):
        super().__init__()
        if stem_channels <= 0:
            raise ValueError("stem_channels must be positive")

        self.num_classes = int(num_classes)
        self.stem_channels = int(stem_channels)
        specs = DEFAULT_INITIAL_BLOCKS if block_specs is None else block_specs
        self.block_specs = [normalize_block_spec(spec) for spec in specs]

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.stem_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU(inplace=True),
        )

        input_channels = self.stem_channels
        self.residual_blocks = nn.ModuleList()
        for spec in self.block_specs:
            block = ResidualBlock(in_channels=input_channels, **spec)
            self.residual_blocks.append(block)
            input_channels = spec["out_channels"]

        self.feature_channels = input_channels
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(self.feature_channels, self.num_classes)

    def architecture_config(self):
        """Return only serializable architecture fields needed for reconstruction."""
        return {
            "num_classes": self.num_classes,
            "stem_channels": self.stem_channels,
            "block_specs": deepcopy(self.block_specs),
            "initial_block_count": len(DEFAULT_INITIAL_BLOCKS),
            "initial_topology_assumption": "four residual blocks; 32 filters; four residual layers each; downsampling flags False, True, True, True",
        }

    @property
    def added_block_specs(self):
        return deepcopy(self.block_specs[len(DEFAULT_INITIAL_BLOCKS):])

    def forward(self, x):
        output = self.stem(x)
        for block in self.residual_blocks:
            output = block(output)
        output = self.global_pool(output)
        output = torch.flatten(output, 1)
        return self.classifier(output)

    def with_added_block(self, block_spec):
        """Create a candidate model and inherit every shape-compatible weight.

        A newly sampled block may change the output width, in which case the
        classifier is necessarily re-initialised.  All prior compatible layers
        retain the parent's learned weights.
        """
        spec = normalize_block_spec(block_spec)
        candidate = PaperModeDPNet(
            num_classes=self.num_classes,
            stem_channels=self.stem_channels,
            block_specs=[*self.block_specs, spec],
        )
        parent_state = self.state_dict()
        candidate_state = candidate.state_dict()
        inherited = {
            name: tensor.detach().clone()
            for name, tensor in parent_state.items()
            if name in candidate_state and candidate_state[name].shape == tensor.shape
        }
        candidate_state.update(inherited)
        candidate.load_state_dict(candidate_state, strict=True)
        return candidate


def save_mode_dp_checkpoint(model, path, extra=None):
    """Save architecture and CPU state together, avoiding shape inference."""
    payload = {
        "architecture": model.architecture_config(),
        "state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, path)


def load_mode_dp_checkpoint(path, device="cpu"):
    """Load a :class:`PaperModeDPNet` checkpoint written by this module."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not {"architecture", "state_dict"}.issubset(payload):
        raise ValueError(f"Not a paper MODE-DP checkpoint: {path}")
    architecture = payload["architecture"]
    model = PaperModeDPNet(
        num_classes=architecture["num_classes"],
        stem_channels=architecture["stem_channels"],
        block_specs=architecture["block_specs"],
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device), payload
