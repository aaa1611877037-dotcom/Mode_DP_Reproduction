"""Pilot actual output-group and intermediate channel pruning on one D-DNN."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from algorithms.residual_channel_pruning import channel_groups, prune_residual_channels
from diagnose_pruning_bn import masks_for_rates, train_epoch
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=4200)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if not 0 <= args.rate < 1 or args.epochs < 1 or args.lr <= 0:
        parser.error("rate must be in [0,1); epochs and lr must be positive")
    source = Path(args.checkpoint)
    parent, _ = load_mode_dp_checkpoint(source, "cpu")
    groups, edges = channel_groups(parent)
    hidden_sizes = [layer.conv1.out_channels for block in parent.residual_blocks for layer in block.layers]
    masks = masks_for_rates(groups + hidden_sizes, [args.rate], args.mask_seed)[args.rate]
    offset = 0
    segmented = []
    for size in groups + hidden_sizes:
        segmented.append(masks[offset:offset + size])
        offset += size
    output_masks, hidden_masks = segmented[:len(groups)], segmented[len(groups):]
    model = prune_residual_channels(parent, output_masks, hidden_masks).to(DEVICE)
    set_seed(args.seed)
    train_loader, val_loader = get_dataloaders(seed=args.seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    before_loss, before_accuracy = evaluate(model, val_loader, criterion, DEVICE)
    _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir()
    result = {"status": "running", "config": {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": args.seed, "mask_seed": args.mask_seed, "nominal_rate": args.rate,
        "epochs": args.epochs, "learning_rate": args.lr, "splits": ["train", "val"],
        "group_widths": groups, "group_edges": edges, "hidden_widths": hidden_sizes,
        "scope": "stem, residual output groups, projection shortcuts, intermediate conv1 and classifier input",
        "mask_policy": "random per group, rounding per group, at least one channel retained",
    }, "output_masks": [x.tolist() for x in output_masks], "hidden_masks": [x.tolist() for x in hidden_masks],
        "before": {"validation_accuracy": before_accuracy, "validation_loss": before_loss},
        "flops": flops, "parameters": sum(p.numel() for p in model.parameters()), "history": []}

    def save():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    best_acc, best_loss, best_epoch = before_accuracy, before_loss, 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"before={before_accuracy:.4%}, GFLOPs={flops/1e9:.4f}, parameters={result['parameters']}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, freeze_bn=False)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        result["history"].append({"epoch": epoch, "train_accuracy": train_acc, "train_loss": train_loss,
                                  "validation_accuracy": val_acc, "validation_loss": val_loss})
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        save()
        print(f"epoch={epoch} train={train_acc:.4%} val={val_acc:.4%}", flush=True)
    checkpoint = checkpoint_dir / "best.pth"
    torch.save({"source_sha256": result["config"]["source_sha256"], "output_masks": result["output_masks"],
                "hidden_masks": result["hidden_masks"], "state_dict": best_state,
                "best_epoch": best_epoch, "validation_accuracy": best_acc}, checkpoint)
    result.update({"status": "complete", "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
                   "best_validation_loss": best_loss, "best_checkpoint": str(checkpoint)})
    save()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
