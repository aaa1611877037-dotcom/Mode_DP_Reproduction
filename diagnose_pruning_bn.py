"""Controlled pruning-rate and BatchNorm-running-statistics experiment.

The masks are nested, uniformly random per residual layer, and independent of
training RNG. Frozen BatchNorm means using inherited running statistics while
still training affine parameters. Only train and validation data are used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from algorithms.structured_pruning import gene_sizes, prune_model
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed


def masks_for_rates(sizes, rates, seed):
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(size) for size in sizes]
    masks = {}
    for rate in rates:
        segments = []
        for size, order in zip(sizes, orders):
            remove = min(int(round(size * rate)), size - 1)
            segment = np.ones(size, dtype=np.uint8)
            segment[order[:remove]] = 0
            segments.append(segment)
        masks[rate] = np.concatenate(segments)
    return masks


def train_epoch(model, loader, optimizer, criterion, freeze_bn):
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    correct = total = 0
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += len(targets)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=4200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--rates", type=float, nargs="+", default=(0.0, 0.1, 0.25))
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or not args.rates or len(set(args.rates)) != len(args.rates) or any(not 0 <= rate < 1 for rate in args.rates):
        parser.error("epochs and lr must be positive; rates must be unique and in [0,1)")
    source = Path(args.checkpoint)
    parent, _ = load_mode_dp_checkpoint(source, "cpu")
    sizes = gene_sizes(parent)
    masks = masks_for_rates(sizes, args.rates, args.mask_seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "running",
        "config": {
            "checkpoint": str(source), "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "seed": args.seed, "mask_seed": args.mask_seed, "epochs": args.epochs,
            "learning_rate": args.lr, "optimizer": "SGD, no momentum or weight decay",
            "rates": args.rates, "mask_policy": "nested random conv1 channels per residual layer; at least one retained",
            "frozen_batchnorm": "running statistics frozen via eval(); affine parameters remain trainable",
            "splits": ["train", "val"], "randomization": "reset training seed after model construction",
        },
        "masks": {str(rate): mask.tolist() for rate, mask in masks.items()},
        "conditions": [],
    }

    def save():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    for rate, mask in masks.items():
        for freeze_bn in (False, True):
            model = prune_model(parent, mask).to(DEVICE)
            set_seed(args.seed)
            train_loader, val_loader = get_dataloaders(seed=args.seed)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
            loss, acc = evaluate(model, val_loader, criterion, DEVICE)
            _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
            bn = next(m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
            initial_counter = int(bn.num_batches_tracked)
            condition = {
                "nominal_pruning_rate": rate, "batchnorm": "frozen_running_stats" if freeze_bn else "update_running_stats",
                "kept_channels": int(mask.sum()), "total_channels": len(mask), "flops": flops,
                "parameters": sum(p.numel() for p in model.parameters()),
                "validation_before": {"loss": loss, "accuracy": acc}, "epochs": [],
            }
            result["conditions"].append(condition)
            save()
            print(f"rate={rate:g} bn={condition['batchnorm']} before={acc:.4%} GFLOPs={flops/1e9:.4f}", flush=True)
            for epoch in range(1, args.epochs + 1):
                train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, freeze_bn)
                val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
                counter_delta = int(bn.num_batches_tracked) - initial_counter
                if (freeze_bn and counter_delta != 0) or (not freeze_bn and counter_delta <= 0):
                    raise RuntimeError("BatchNorm running-statistics mode check failed")
                condition["epochs"].append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                                             "validation_loss": val_loss, "validation_accuracy": val_acc,
                                             "first_bn_batches_tracked_delta": counter_delta})
                save()
                print(f"rate={rate:g} bn={condition['batchnorm']} epoch={epoch} train={train_acc:.4%} val={val_acc:.4%}", flush=True)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result["status"] = "complete"
    save()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
