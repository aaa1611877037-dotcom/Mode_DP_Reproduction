"""Compare fine-tuning learning rates on fixed unpruned and pruned models.

All conditions inherit the same checkpoint. The pruned mask comes from the
completed pilot and is held constant. Each condition resets the random seed
after model construction so image order and augmentation are matched.
Only the training and validation splits are used.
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
from utils.train_utils import DEVICE, evaluate, get_dataloaders, set_seed, train_one_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--pilot-evaluations", default="experiments/paper_mode_dp/seed_42/pruning_pilot_20261120/evaluations.json")
    parser.add_argument("--pilot-candidate", default="g000_i003")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=(0.01, 0.001, 0.0001))
    args = parser.parse_args()
    if args.epochs < 1 or not args.learning_rates or any(lr <= 0 for lr in args.learning_rates):
        parser.error("epochs and learning rates must be positive")

    source = Path(args.checkpoint)
    pilot = json.loads(Path(args.pilot_evaluations).read_text(encoding="utf-8"))
    candidate = next((item for item in pilot if item["name"] == args.pilot_candidate), None)
    if candidate is None:
        raise ValueError(f"Candidate {args.pilot_candidate} not found")
    parent, _ = load_mode_dp_checkpoint(source, "cpu")
    genome = np.asarray(candidate["genome"], dtype=np.uint8)
    if len(genome) != sum(gene_sizes(parent)):
        raise ValueError("Pilot genome does not match checkpoint architecture")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "running",
        "config": {
            "checkpoint": str(source),
            "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pilot_candidate": args.pilot_candidate,
            "pilot_evaluations": args.pilot_evaluations,
            "seed": args.seed,
            "epochs": args.epochs,
            "learning_rates": list(args.learning_rates),
            "optimizer": "SGD without momentum or weight decay",
            "randomization": "reset seed after model construction for every condition",
            "splits": ["train", "val"],
        },
        "conditions": [],
    }

    def save():
        (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    for name, mask in (("unpruned", np.ones(sum(gene_sizes(parent)), dtype=np.uint8)), ("pruned", genome)):
        for lr in args.learning_rates:
            model = prune_model(parent, mask).to(DEVICE)
            set_seed(args.seed)
            train_loader, val_loader = get_dataloaders(seed=args.seed)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            loss, acc = evaluate(model, val_loader, criterion, DEVICE)
            condition = {"model": name, "learning_rate": lr,
                         "kept_channels": int(mask.sum()), "total_channels": len(mask),
                         "validation_before": {"loss": loss, "accuracy": acc}, "epochs": []}
            result["conditions"].append(condition)
            save()
            print(f"{name} lr={lr:g} before: val_acc={acc:.4%} val_loss={loss:.4f}", flush=True)
            for epoch in range(1, args.epochs + 1):
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
                val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
                condition["epochs"].append({"epoch": epoch, "train_loss": train_loss,
                                            "train_accuracy": train_acc, "validation_loss": val_loss,
                                            "validation_accuracy": val_acc})
                save()
                print(f"{name} lr={lr:g} epoch={epoch}: train_acc={train_acc:.4%} val_acc={val_acc:.4%} val_loss={val_loss:.4f}", flush=True)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result["status"] = "complete"
    save()
    print(f"Complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
