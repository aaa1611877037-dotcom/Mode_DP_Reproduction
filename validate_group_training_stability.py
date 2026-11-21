"""Repeat fixed group-pruned genotypes over paired fine-tuning seeds.

All architectures are fixed before this experiment. Models restart from the
same pretrained D-DNN for every training seed. Selection and reported results
use only the validation split, never the test split.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.nn as nn

from algorithms.group_genome import checkpoint_sha256, genome_layout, model_from_genome
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DATA_DIR, DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.atomic_io import atomic_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--comparison", default="experiments/paper_mode_dp/seed_42/group_mode_multiseed_20261120/summary.json")
    parser.add_argument("--pilot-dir", help="Use the selected knee of a completed group MODE pilot.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[42, 52, 62])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if len(set(args.training_seeds)) != len(args.training_seeds) or not args.training_seeds or args.epochs < 1 or args.lr <= 0:
        parser.error("Training seeds must be distinct, epochs and lr positive")
    parent_path = Path(args.parent)
    parent_hash = checkpoint_sha256(parent_path)
    provenance = dataset_identity(args.data_dir)
    parent, parent_payload = load_mode_dp_checkpoint(parent_path, "cpu")
    require_compatible(parent_payload.get("extra", {}).get("dataset_provenance"), provenance, "Parent checkpoint")
    group_sizes, hidden_sizes = genome_layout(parent)
    choices = [{"name": "unpruned", "genome": np.ones(sum(group_sizes + hidden_sizes), dtype=np.uint8).tolist(),
                "origin": "unpruned parent"}]
    if args.pilot_dir:
        pilot = Path(args.pilot_dir)
        comparison = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
        pilot_config = json.loads((pilot / "config.json").read_text(encoding="utf-8"))
        if comparison["status"] != "complete" or pilot_config["source_sha256"] != parent_hash:
            raise ValueError("Source pilot incomplete or parent differs")
        require_compatible(pilot_config.get("dataset_provenance"), provenance, "Pilot configuration")
        source_checkpoint = comparison["selected_checkpoint"]
        payload = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        require_compatible(payload.get("dataset_provenance"), provenance, "Pilot checkpoint")
        if payload["source_sha256"] != parent_hash:
            raise ValueError("Prior knee is associated with a different source checkpoint")
        selected = next(x for x in comparison["population"] if x["name"] == comparison["selected_knee"])
        if selected["genome"] != payload["genome"]:
            raise ValueError("Selected knee genome and checkpoint differ")
        choices.append({"name": "pilot_knee", "genome": payload["genome"], "origin": source_checkpoint})
    else:
        comparison = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
        if comparison["status"] != "complete":
            raise ValueError("Source comparison must be complete")
        for method in ("floor_clip", "stochastic_clip"):
            row = next(r for r in comparison["runs"] if r["seed"] == 62 and r["method"] == method)
            payload = torch.load(row["knee_checkpoint"], map_location="cpu", weights_only=True)
            if payload["source_sha256"] != parent_hash:
                raise ValueError("Prior knee is associated with a different source checkpoint")
            choices.append({"name": method + "_seed62_knee", "genome": payload["genome"],
                            "origin": row["knee_checkpoint"]})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    result = {"status": "running", "config": {
        "parent": str(parent_path), "parent_sha256": parent_hash, "comparison": args.comparison if not args.pilot_dir else None,
        "pilot_dir": args.pilot_dir, "dataset_provenance": provenance,
        "training_seeds": args.training_seeds, "epochs": args.epochs, "learning_rate": args.lr,
        "optimizer": "SGD without momentum or weight decay", "batchnorm": "update running statistics",
        "data": "train and validation only", "masks_selected_by": "selected pilot knee" if args.pilot_dir else "two seed-62 knees from earlier validation-based search",
        "rng": "reset training seed after model construction for each condition",
        "checkpoint_policy": "best validation accuracy among epochs 0..N; loss breaks ties",
        "timing": "wall time per epoch covers train+validation; candidate time includes construction, initial validation, FLOPs, epoch diagnostics and checkpoint save",
    }, "models": [{"name": x["name"], "genome": x["genome"], "origin": x["origin"]} for x in choices],
        "runs": []}

    def save():
        atomic_write(output / "results.json", lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    save()
    for choice in choices:
        for seed in args.training_seeds:
            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)
            candidate_started = time.perf_counter()
            model, genome = model_from_genome(parent, choice["genome"])
            model.to(DEVICE)
            set_seed(seed)
            train_loader, val_loader = get_dataloaders(seed=seed, data_dir=args.data_dir)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
            val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
            _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
            best_acc, best_loss, best_epoch = val_acc, val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            run = {"model": choice["name"], "training_seed": seed, "flops": flops,
                   "validation_before": {"accuracy": val_acc, "loss": val_loss}, "epochs": []}
            result["runs"].append(run)
            save()
            print(f"{choice['name']} seed={seed} before={val_acc:.4%}, GFLOPs={flops/1e9:.4f}", flush=True)
            for epoch in range(1, args.epochs + 1):
                epoch_started = time.perf_counter()
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
                val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize(DEVICE)
                epoch_seconds = time.perf_counter() - epoch_started
                run["epochs"].append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                                      "validation_loss": val_loss, "validation_accuracy": val_acc,
                                      "train_and_validation_wall_seconds": epoch_seconds})
                if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
                    best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save()
                print(f"{choice['name']} seed={seed} epoch={epoch} val={val_acc:.4%}", flush=True)
            checkpoint = checkpoints / f"{choice['name']}_seed_{seed}_best.pth"
            torch.save({"source_sha256": parent_hash, "dataset_provenance": provenance, "genome": genome.tolist(), "state_dict": best_state,
                        "best_epoch": best_epoch, "validation_accuracy": best_acc}, checkpoint)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)
            run.update({"best_epoch": best_epoch, "best_validation_accuracy": best_acc,
                        "best_validation_loss": best_loss, "checkpoint": str(checkpoint),
                        "candidate_wall_seconds": time.perf_counter() - candidate_started})
            save()
            del model, optimizer, best_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result["aggregate"] = {}
    for choice in choices:
        runs = [r for r in result["runs"] if r["model"] == choice["name"]]
        final = [r["epochs"][-1]["validation_accuracy"] for r in runs]
        best = [r["best_validation_accuracy"] for r in runs]
        result["aggregate"][choice["name"]] = {
            "final_accuracy_mean": statistics.mean(final),
            "final_accuracy_sample_std": statistics.stdev(final) if len(final) > 1 else None,
            "best_accuracy_mean": statistics.mean(best),
            "best_accuracy_sample_std": statistics.stdev(best) if len(best) > 1 else None,
        }
    result["status"] = "complete"
    save()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
