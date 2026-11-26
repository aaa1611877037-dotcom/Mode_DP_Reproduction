"""Evaluate a completed exploratory retrained knee on fixed val/test splits."""
import argparse
import hashlib
import json
from pathlib import Path

import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from algorithms.group_genome import load_group_checkpoint
from evaluate_deepening_test import evaluate, get_eval_loader, save_confusion_matrix
from profile_dynamic_model import count_parameters, profile_flops
from utils.train_utils import DATA_DIR, DEVICE, IMAGE_SIZE
from utils.dataset_provenance import dataset_identity, require_compatible


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain-dir", default="experiments/paper_mode_dp/seed_42/knee_retrain_seed_72_20261120")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    retrain = Path(args.retrain_dir)
    manifest = json.loads((retrain / "manifest.json").read_text(encoding="utf-8"))
    data_provenance = dataset_identity(args.data_dir)
    require_compatible(manifest["config"].get("dataset_provenance"), data_provenance, "Retraining manifest")
    if manifest["status"] != "complete" or manifest["completed_epochs"] != manifest["config"]["epochs"]:
        raise ValueError("Retraining must be complete before final evaluation")
    parent_path = Path(manifest["config"]["parent"])
    checkpoint_path = Path(manifest["best_final_checkpoint"])
    if sha256(parent_path) != manifest["config"]["parent_sha256"]:
        raise ValueError("Parent checkpoint hash differs from retraining configuration")
    model, payload = load_group_checkpoint(parent_path, checkpoint_path, DEVICE)
    if payload["best"] != manifest["best"] or payload["retrain_config"] != manifest["config"]:
        raise ValueError("Final checkpoint metadata does not match retraining manifest")
    val_loader, val_classes = get_eval_loader("val", args.data_dir)
    test_loader, test_classes = get_eval_loader("test", args.data_dir)
    if val_classes != test_classes or len(test_classes) != model.num_classes:
        raise ValueError("Validation/test class mapping differs from model")
    criterion = nn.CrossEntropyLoss()
    val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion)
    if abs(val_accuracy - manifest["best"]["validation_accuracy"]) > 1e-12 or abs(val_loss - manifest["best"]["validation_loss"]) > 1e-7:
        raise ValueError("Restored checkpoint does not reproduce best validation metrics")
    test_loss, test_accuracy, labels, predictions = evaluate(model, test_loader, criterion)
    modules, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
    result = {
        "model": "Exploratory grouped-pruned D-DNN after retraining",
        "dataset_provenance": data_provenance,
        "retrain_manifest": str(retrain / "manifest.json"), "parent": str(parent_path),
        "parent_sha256": sha256(parent_path), "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path), "retraining_seed": manifest["config"]["retrain_seed"],
        "best_epoch": manifest["best"]["epoch"], "completed_epochs": manifest["completed_epochs"],
        "class_names": test_classes, "validation_samples": len(val_loader.dataset),
        "validation_loss": val_loss, "validation_accuracy": val_accuracy,
        "test_samples": len(test_loader.dataset), "test_loss": test_loss, "test_accuracy": test_accuracy,
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(test_classes))).tolist(),
        "parameters": count_parameters(model), "input_shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
        "flops": flops, "gflops": flops / 1e9,
        "flops_convention": "Per-image Conv2d and Linear only; two operations per multiply-accumulate; excludes BN, activations, pooling and bias additions.",
        "flops_by_module": modules,
        "interpretation": "One validation-selected retraining seed from a small exploratory search, not a full-paper reproduction. Consult the recorded dataset provenance and experiment history to assess prior test-data exposure.",
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "classification_report.txt").write_text(
        classification_report(labels, predictions, target_names=test_classes, digits=4, zero_division=0), encoding="utf-8")
    save_confusion_matrix(labels, predictions, test_classes, output)
    print(f"Validation: {val_accuracy:.4%}; test: {test_accuracy:.4%}; macro F1: {result['f1_macro']:.4f}")
    print(f"Parameters: {result['parameters']['total']:,}; GFLOPs: {result['gflops']:.4f}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
