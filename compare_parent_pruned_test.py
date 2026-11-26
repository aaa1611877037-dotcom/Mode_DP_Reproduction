"""Evaluate a fixed parent and reproduce prior fixed-knee test predictions.

Saves test image identifiers and predictions, not image pixels. This compares
one unpruned parent with three correlated retraining seeds, not four independent
architecture searches or an external blind test.
"""
import argparse
import json
from pathlib import Path

import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

from algorithms.group_genome import checkpoint_sha256, load_group_checkpoint
from evaluate_deepening_test import evaluate, get_eval_loader
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import count_parameters, profile_flops
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE


ROOT = Path("experiments/paper_mode_dp/split_exact_groups_20261121")
PARENT = ROOT / "formal_seed_42/checkpoints/final_deepened_parent.pth"
DATA = Path("datasets/NEU-CLS-split-exact-groups-20261121")
PRIOR = ROOT / "knee_retrain_test_aggregate_20261123.json"
PROTOCOL = ROOT / "knee_retrain_test_protocol_20261123.json"


def paired_counts(labels, reference, comparison):
    if not (len(labels) == len(reference) == len(comparison)):
        raise ValueError("Prediction lengths differ")
    return {"both_correct": sum(a == t and b == t for t, a, b in zip(labels, reference, comparison)),
            "parent_only_correct": sum(a == t and b != t for t, a, b in zip(labels, reference, comparison)),
            "pruned_only_correct": sum(a != t and b == t for t, a, b in zip(labels, reference, comparison)),
            "both_incorrect": sum(a != t and b != t for t, a, b in zip(labels, reference, comparison)),
            "prediction_changes": sum(a != b for a, b in zip(reference, comparison))}


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2), encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if prior["status"] != "complete":
        raise ValueError("Prior pruned test evaluation is incomplete")
    data = dataset_identity(DATA)
    if data["sha256"] != protocol["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from fixed test protocol")
    parent_hash = checkpoint_sha256(PARENT)
    parent, payload = load_mode_dp_checkpoint(PARENT, DEVICE)
    require_compatible(payload.get("extra", {}).get("dataset_provenance"), data, "Parent checkpoint")
    summary = json.loads((ROOT / "formal_seed_42/results/deepening_summary.json").read_text(encoding="utf-8"))
    expected_parent = summary["rounds"][-1]
    prior_by_seed = {r["seed"]: r for r in prior["results"]}
    if set(prior_by_seed) != {72, 82, 92}:
        raise ValueError("Expected exactly three prior pruned model results")
    fixed = []
    for spec in protocol["models"]:
        previous = json.loads(Path(prior_by_seed[spec["seed"]]["result_path"]).read_text(encoding="utf-8"))
        if (previous["checkpoint_sha256"] != spec["sha256"] or
                checkpoint_sha256(previous["checkpoint"]) != spec["sha256"] or
                previous["parent_sha256"] != parent_hash or
                previous["dataset_provenance"]["sha256"] != data["sha256"]):
            raise ValueError("Previously evaluated checkpoint or provenance does not match")
        fixed.append((spec, previous))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "protocol.json", {"parent_checkpoint": str(PARENT), "parent_sha256": parent_hash,
               "dataset_provenance": data, "pruned_protocol": str(PROTOCOL), "pruned_models": protocol["models"],
               "analysis": "fixed models on same test images; compare correct/incorrect outcomes without model selection",
               "limits": protocol["limitations"]})
    val_loader, val_classes = get_eval_loader("val", DATA)
    test_loader, test_classes = get_eval_loader("test", DATA)
    if val_classes != test_classes:
        raise ValueError("Validation/test class maps differ")
    criterion = nn.CrossEntropyLoss()
    val_loss, val_acc, _, _ = evaluate(parent, val_loader, criterion)
    if abs(val_acc - expected_parent["parent_validation_accuracy"]) > 1e-12 or abs(val_loss - expected_parent["parent_validation_loss"]) > 1e-7:
        raise ValueError("Parent validation metrics differ from deepening record")
    loss, acc, labels, parent_predictions = evaluate(parent, test_loader, criterion)
    samples = test_loader.dataset.samples
    if labels != [target for _, target in samples]:
        raise ValueError("Prediction labels do not match dataset order")
    _, flops = profile_flops(parent, IMAGE_SIZE, DEVICE)
    result = {"status": "running", "dataset_provenance": data, "class_names": test_classes,
              "parent": {"checkpoint": str(PARENT), "checkpoint_sha256": parent_hash,
                         "validation_accuracy": val_acc, "validation_loss": val_loss,
                         "test_accuracy": acc, "test_loss": loss,
                         "macro_f1": f1_score(labels, parent_predictions, average="macro", zero_division=0),
                         "confusion_matrix": confusion_matrix(labels, parent_predictions, labels=range(len(test_classes))).tolist(),
                         "parameters": count_parameters(parent)["total"], "flops": flops}, "pruned": []}
    write_json(args.output_dir / "results.json", result)
    predictions = {}
    print(f"parent: test={acc:.4%}, macro_f1={result['parent']['macro_f1']:.4f}", flush=True)
    del parent
    for spec, previous in fixed:
        model, checkpoint = load_group_checkpoint(PARENT, previous["checkpoint"], DEVICE)
        require_compatible(checkpoint["retrain_config"].get("dataset_provenance"), data, "Retrained checkpoint")
        if checkpoint["best"]["epoch"] != spec["best_epoch"] or checkpoint["retrain_config"]["retrain_seed"] != spec["seed"]:
            raise ValueError("Retraining checkpoint metadata differs from protocol")
        vloss, vacc, _, _ = evaluate(model, val_loader, criterion)
        if abs(vacc - previous["validation_accuracy"]) > 1e-12 or abs(vloss - previous["validation_loss"]) > 1e-7:
            raise ValueError("Pruned validation results changed")
        tloss, tacc, current_labels, predicted = evaluate(model, test_loader, criterion)
        matrix = confusion_matrix(current_labels, predicted, labels=range(len(test_classes))).tolist()
        macro_f1 = f1_score(current_labels, predicted, average="macro", zero_division=0)
        if (current_labels != labels or abs(tacc - previous["test_accuracy"]) > 1e-12 or
                abs(tloss - previous["test_loss"]) > 1e-7 or abs(macro_f1 - previous["f1_macro"]) > 1e-12 or
                matrix != previous["confusion_matrix"]):
            raise ValueError("Pruned test predictions do not reproduce previous aggregate results")
        _, model_flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        parameters = count_parameters(model)["total"]
        if model_flops != previous["flops"] or parameters != previous["parameters"]["total"]:
            raise ValueError("Pruned model complexity changed")
        predictions[str(spec["seed"])] = predicted
        result["pruned"].append({"seed": spec["seed"], "checkpoint_sha256": spec["sha256"],
                                 "test_accuracy": tacc, "macro_f1": macro_f1, "flops": model_flops,
                                 "parameters": parameters, "paired_counts": paired_counts(labels, parent_predictions, predicted)})
        write_json(args.output_dir / "results.json", result)
        print(f"seed {spec['seed']}: test={tacc:.4%}, prior result matched", flush=True)
        del model
    rows = [{"image": Path(path).resolve().relative_to(DATA.resolve() / "test").as_posix(), "true_class": test_classes[label],
             "parent_prediction": test_classes[parent_predictions[i]],
             "pruned_predictions": {seed: test_classes[values[i]] for seed, values in predictions.items()}}
            for i, ((path, _), label) in enumerate(zip(samples, labels))]
    write_json(args.output_dir / "predictions.json", {"samples": rows})
    result["status"] = "complete"
    result["test_samples"] = len(labels)
    result["predictions_file"] = str(args.output_dir / "predictions.json")
    result["limits"] = protocol["limitations"]
    write_json(args.output_dir / "results.json", result)
    print(f"Complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
