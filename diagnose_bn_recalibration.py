"""Compare validation before/after re-estimating BatchNorm on training images.

Model weights and affine parameters are never changed. All running statistics
are reset and accumulated with PyTorch cumulative batch averaging, using one
unaugmented, sequential pass over the training split. This is a paired
diagnostic; recalibration itself does not access the validation or test split.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from algorithms.structured_pruning import prune_model
from evaluate_deepening_test import get_eval_loader
from models.paper_mode_dp import load_mode_dp_checkpoint
from utils.train_utils import DEVICE, evaluate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recalibrate(model, loader):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns or any(not m.track_running_stats for m in bns):
        raise ValueError("Model must contain BatchNorm layers with running statistics")
    momenta = [m.momentum for m in bns]
    model.eval()
    for module in bns:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    with torch.no_grad():
        for inputs, _ in loader:
            model(inputs.to(DEVICE))
    for module, momentum in zip(bns, momenta):
        module.momentum = momentum
    model.eval()
    return [int(m.num_batches_tracked) for m in bns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--mask-results", default="experiments/paper_mode_dp/seed_42/mask_validation_20261120/results.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    parent_path = Path(args.parent)
    source = json.loads(Path(args.mask_results).read_text(encoding="utf-8"))
    if source["status"] != "complete" or source["config"]["checkpoint_sha256"] != digest(parent_path):
        raise ValueError("Mask experiment must be complete and match the parent checkpoint")
    parent, _ = load_mode_dp_checkpoint(parent_path, "cpu")
    train_loader, train_classes = get_eval_loader("train")
    val_loader, val_classes = get_eval_loader("val")
    if train_classes != val_classes:
        raise ValueError("Training and validation class mappings differ")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "running", "config": {
        "parent": str(parent_path), "parent_sha256": digest(parent_path), "mask_results": args.mask_results,
        "calibration": "reset BN stats, cumulative batch average, one sequential non-augmented training pass",
        "calibration_samples": len(train_loader.dataset), "batch_size": train_loader.batch_size,
        "validation_samples": len(val_loader.dataset), "selection_note": "pruned checkpoints were selected by validation accuracy in the preceding experiment",
    }, "models": []}

    def save():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    entries = [("unpruned", None)] + [(f"mask_{run['mask_seed']}", run) for run in source["runs"]]
    for name, run in entries:
        if run is None:
            model, _ = load_mode_dp_checkpoint(parent_path, "cpu")
            checkpoint_path = parent_path
        else:
            checkpoint_path = Path(run["checkpoint"])
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if payload["source_sha256"] != result["config"]["parent_sha256"] or payload["genome"] != run["genome"]:
                raise ValueError(f"Checkpoint and recorded mask differ: {checkpoint_path}")
            model = prune_model(parent, np.array(payload["genome"], dtype=np.uint8))
            model.load_state_dict(payload["state_dict"], strict=True)
        model = model.to(DEVICE)
        before_loss, before_acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), DEVICE)
        original_parameters = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        batches = recalibrate(model, train_loader)
        if any(not torch.equal(p.detach().cpu(), original_parameters[name]) for name, p in model.named_parameters()):
            raise RuntimeError("Recalibration unexpectedly changed model parameters")
        after_loss, after_acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), DEVICE)
        item = {"model": name, "checkpoint": str(checkpoint_path), "checkpoint_sha256": digest(checkpoint_path),
                "before": {"validation_accuracy": before_acc, "validation_loss": before_loss},
                "after": {"validation_accuracy": after_acc, "validation_loss": after_loss},
                "batchnorm_layers": len(batches), "batch_counts": sorted(set(batches)),
                "parameters_unchanged": True}
        result["models"].append(item)
        save()
        print(f"{name}: validation {before_acc:.4%} -> {after_acc:.4%}; loss {before_loss:.4f} -> {after_loss:.4f}", flush=True)
        del model, original_parameters
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["status"] = "complete"
    save()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
