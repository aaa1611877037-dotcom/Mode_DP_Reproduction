"""Evaluate the selected paper-aligned D-DNN and count its Conv/Linear FLOPs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from evaluate_deepening_test import evaluate, get_eval_loader, save_confusion_matrix
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import count_parameters, profile_flops
from utils.train_utils import DATA_DIR, DEVICE, IMAGE_SIZE
from utils.dataset_provenance import dataset_identity, require_compatible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output-dir", default="experiments/paper_mode_dp/seed_42/results/baseline_evaluation")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    if (Path(args.data_dir).resolve() != DATA_DIR.resolve()
            and output_dir == Path("experiments/paper_mode_dp/seed_42/results/baseline_evaluation")):
        raise ValueError("A non-default dataset requires an explicit isolated --output-dir")
    if Path(args.data_dir).resolve() != DATA_DIR.resolve() and output_dir.exists():
        raise FileExistsError("Output directory already exists for the non-default dataset")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model, payload = load_mode_dp_checkpoint(checkpoint, DEVICE)
    data_provenance = dataset_identity(args.data_dir)
    require_compatible(payload.get("extra", {}).get("dataset_provenance"), data_provenance, "Checkpoint")
    output_dir.mkdir(parents=True, exist_ok=True)
    val_loader, val_classes = get_eval_loader("val", args.data_dir)
    test_loader, test_classes = get_eval_loader("test", args.data_dir)
    if val_classes != test_classes or len(test_classes) != model.num_classes:
        raise ValueError("Class mappings or model output dimensions do not match")

    criterion = nn.CrossEntropyLoss()
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
    test_loss, test_acc, labels, predictions = evaluate(model, test_loader, criterion)
    modules, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
    result = {
        "model": "PaperModeDPNet, unpruned D-DNN",
        "checkpoint": str(checkpoint),
        "dataset_provenance": data_provenance,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seed": payload.get("extra", {}).get("seed"),
        "architecture": model.architecture_config(),
        "parameters": count_parameters(model),
        "input_shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
        "flops": flops,
        "gflops": flops / 1e9,
        "flops_convention": "Per-image Conv2d and Linear only; two operations per multiply-accumulate, excludes batch normalization, activations, pooling and bias additions.",
        "flops_by_module": modules,
        "class_names": test_classes,
        "validation_samples": len(val_loader.dataset),
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "test_samples": len(test_loader.dataset),
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(test_classes))).tolist(),
    }
    (output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(
        classification_report(labels, predictions, target_names=test_classes, digits=4, zero_division=0),
        encoding="utf-8",
    )
    save_confusion_matrix(labels, predictions, test_classes, output_dir)
    print(f"Validation accuracy: {val_acc:.4%}; test accuracy: {test_acc:.4%}")
    print(f"Macro F1: {result['f1_macro']:.4f}; parameters: {result['parameters']['total']:,}; FLOPs: {flops:,} ({flops / 1e9:.4f} GFLOPs)")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
