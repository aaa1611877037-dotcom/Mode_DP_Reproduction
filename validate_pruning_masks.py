"""Validate random pruning masks using a fixed training seed and validation split."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
import torch.nn as nn

from algorithms.structured_pruning import gene_sizes, prune_model
from diagnose_pruning_bn import masks_for_rates, train_epoch
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mask-seeds", type=int, nargs="+", default=[4200, 4201, 4202, 4203, 4204])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if not args.mask_seeds or len(set(args.mask_seeds)) != len(args.mask_seeds) or not 0 <= args.rate < 1 or args.epochs < 1 or args.lr <= 0:
        parser.error("mask seeds must be distinct; rate in [0,1); epochs and learning rate positive")

    source = Path(args.checkpoint)
    parent, _ = load_mode_dp_checkpoint(source, "cpu")
    sizes = gene_sizes(parent)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {"status": "running", "config": {
        "checkpoint": str(source), "checkpoint_sha256": source_hash,
        "mask_seeds": args.mask_seeds, "training_seed": args.seed,
        "nominal_pruning_rate": args.rate, "epochs": args.epochs, "learning_rate": args.lr,
        "mask_policy": "independent uniformly random conv1 filters per layer, rounded per layer",
        "optimizer": "SGD without momentum or weight decay",
        "batchnorm": "update running statistics and affine parameters",
        "randomization": "reset training seed after model construction for each mask",
        "splits": ["train", "val"],
        "best_epoch_policy": "highest validation accuracy among epochs 0..N, validation loss breaks ties",
    }, "runs": []}

    def save_results():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save_results()
    for mask_seed in args.mask_seeds:
        mask = masks_for_rates(sizes, [args.rate], mask_seed)[args.rate]
        model = prune_model(parent, mask).to(DEVICE)
        set_seed(args.seed)
        train_loader, val_loader = get_dataloaders(seed=args.seed)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        best_acc, best_loss, best_epoch = val_acc, val_loss, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        run = {"mask_seed": mask_seed, "genome": mask.tolist(), "kept_channels": int(mask.sum()),
               "total_channels": len(mask), "flops": flops, "parameters": sum(p.numel() for p in model.parameters()),
               "validation_before": {"accuracy": val_acc, "loss": val_loss}, "epochs": []}
        result["runs"].append(run)
        save_results()
        print(f"mask={mask_seed} before={val_acc:.4%} GFLOPs={flops / 1e9:.4f}", flush=True)
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, freeze_bn=False)
            val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
            run["epochs"].append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                                  "validation_loss": val_loss, "validation_accuracy": val_acc})
            if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
                best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_results()
            print(f"mask={mask_seed} epoch={epoch} train={train_acc:.4%} val={val_acc:.4%}", flush=True)
        path = checkpoints / f"mask_{mask_seed}_best.pth"
        torch.save({"genome": mask.tolist(), "state_dict": best_state, "source_sha256": source_hash,
                    "best_epoch": best_epoch, "validation_accuracy": best_acc}, path)
        run.update({"best_epoch": best_epoch, "best_validation_accuracy": best_acc,
                    "best_validation_loss": best_loss, "checkpoint": str(path)})
        save_results()
        del model, optimizer, best_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final = [run["epochs"][-1]["validation_accuracy"] for run in result["runs"]]
    best = [run["best_validation_accuracy"] for run in result["runs"]]
    result["aggregate"] = {
        "count": len(final), "final_accuracy_mean": statistics.mean(final),
        "final_accuracy_sample_std": statistics.stdev(final) if len(final) > 1 else None,
        "best_accuracy_mean": statistics.mean(best),
        "best_accuracy_sample_std": statistics.stdev(best) if len(best) > 1 else None,
    }
    result["status"] = "complete"
    save_results()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
