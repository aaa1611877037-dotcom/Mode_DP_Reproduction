"""Profile DynamicResNet50 parameters and convolution/linear FLOPs.

The counter follows Eqs. (10)--(11) in the MODE-DP paper: a convolution
uses ``2 * Cin * K^2 * Hout * Wout * Cout`` operations and a linear layer
uses ``2 * Cin * Cout``.  Batch-normalisation, activation and pooling are
intentionally excluded, so the reported quantity is comparable with the
paper's convolutional-filter pruning objective.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from models.dynamic_resnet50 import DynamicResNet50
from utils.train_utils import DEVICE, IMAGE_SIZE


def count_parameters(model):
    """Return total and trainable parameter counts."""
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def profile_flops(model, input_size, device):
    """Return per-module and total Conv2d/Linear FLOPs for one image."""
    records = []
    handles = []

    def conv_hook(name):
        def hook(module, inputs, output):
            input_tensor = inputs[0]
            batch_size = output.shape[0]
            output_height, output_width = output.shape[-2:]
            kernel_height, kernel_width = module.kernel_size
            input_channels = input_tensor.shape[1]
            operations = (
                2
                * batch_size
                * (input_channels // module.groups)
                * kernel_height
                * kernel_width
                * output_height
                * output_width
                * module.out_channels
            )
            records.append({
                "name": name,
                "type": "Conv2d",
                "input_shape": list(input_tensor.shape),
                "output_shape": list(output.shape),
                "flops": int(operations),
            })
        return hook

    def linear_hook(name):
        def hook(module, inputs, output):
            input_tensor = inputs[0]
            batch_size = output.shape[0]
            operations = 2 * batch_size * input_tensor.shape[-1] * module.out_features
            records.append({
                "name": name,
                "type": "Linear",
                "input_shape": list(input_tensor.shape),
                "output_shape": list(output.shape),
                "flops": int(operations),
            })
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook(name)))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook(name)))

    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, input_size, input_size, device=device))
    finally:
        for handle in handles:
            handle.remove()

    return records, sum(record["flops"] for record in records)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile one DynamicResNet50 checkpoint with the MODE-DP FLOPs convention."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--residual-blocks", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    model = DynamicResNet50(
        num_classes=6,
        channels=64,
        num_residual_blocks=args.residual_blocks,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)

    modules, total_flops = profile_flops(model, args.input_size, DEVICE)
    result = {
        "model": "D-DNN (DynamicResNet50)",
        "checkpoint": str(checkpoint_path),
        "residual_blocks": args.residual_blocks,
        "input_shape": [1, 3, args.input_size, args.input_size],
        "flops": int(total_flops),
        "gflops": total_flops / 1_000_000_000,
        "parameters": count_parameters(model),
        "convention": (
            "Per-image forward-pass Conv2d and Linear FLOPs only; "
            "2 * Cin * Kh * Kw * Hout * Wout * Cout for Conv2d and "
            "2 * Cin * Cout for Linear. Pooling, BatchNorm, activations "
            "and bias additions are excluded."
        ),
        "modules": modules,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"FLOPs: {result['flops']:,} ({result['gflops']:.4f} GFLOPs)")
    print(f"Parameters: {result['parameters']['total']:,}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
