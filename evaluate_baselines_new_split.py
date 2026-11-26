"""Evaluate every validation-selected checkpoint from a completed baseline queue."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import confusion_matrix, f1_score

from algorithms.group_genome import checkpoint_sha256
from compare_parent_pruned_test import paired_counts, write_json
from evaluate_deepening_test import evaluate, get_eval_loader
from profile_dynamic_model import count_parameters, profile_flops
from train_baseline_new_split import create_model
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_checkpoints(queue, data):
    config = queue["config"]
    expected = {(model, seed) for model in config["models"] for seed in config["seeds"]}
    runs = queue["runs"]
    if (queue["status"] != "complete" or not expected or len(runs) != len(expected)
            or {(run["model"], run["seed"]) for run in runs} != expected):
        raise ValueError("Baseline queue must contain one completed run per model and seed")
    fixed = []
    for run in runs:
        manifest = read_json(run["manifest"])
        settings = manifest["config"]
        require_compatible(settings["dataset_provenance"], data, run["manifest"])
        if (run["status"] != "complete" or manifest["status"] != "complete"
                or manifest["completed_epochs"] != settings["epochs"] or settings["epochs"] != config["epochs"]
                or settings["learning_rate"] != config["learning_rate"]
                or (settings["model"], settings["seed"]) != (run["model"], run["seed"])
                or manifest["best"] != run["best"]):
            raise ValueError(f"Inconsistent run metadata in {run['manifest']}")
        checkpoint = manifest["best_checkpoint"]
        if checkpoint_sha256(checkpoint) != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs from the queue record: {checkpoint}")
        fixed.append({"model": run["model"], "seed": run["seed"], "manifest": run["manifest"],
                      "checkpoint": checkpoint, "checkpoint_sha256": run["checkpoint_sha256"],
                      "best": manifest["best"]})
    return fixed


def summarize(rows):
    result = {}
    for metric in ("test_accuracy", "macro_f1"):
        values = [row[metric] for row in rows]
        result[metric] = {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    queue = read_json(args.queue)
    data = dataset_identity(queue["config"]["dataset_provenance"]["path"])
    require_compatible(queue["config"]["dataset_provenance"], data, "Baseline queue")
    reference_path = args.reference_dir / "results.json"
    reference = read_json(reference_path)
    if reference["status"] != "complete":
        raise ValueError("Parent/pruned reference evaluation is incomplete")
    require_compatible(reference["dataset_provenance"], data, "Parent/pruned reference")
    fixed = fixed_checkpoints(queue, data)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "protocol.json", {
        "queue": str(args.queue), "reference": str(reference_path), "dataset_provenance": data,
        "checkpoints": fixed, "selection": "Validation-selected checkpoints from the completed queue",
        "metrics": ["test accuracy", "test loss", "macro F1", "confusion matrix", "per-image predictions",
                    "parameter count", "per-image Conv2d and Linear FLOPs"],
        "aggregation": "Arithmetic mean and sample standard deviation across seeds on the same test split",
    })

    val_loader, val_classes = get_eval_loader("val", data["path"])
    test_loader, classes = get_eval_loader("test", data["path"])
    if val_classes != classes or classes != reference["class_names"]:
        raise ValueError("Class ordering differs from the reference evaluation")
    test_root = Path(data["path"]) / "test"
    samples = test_loader.dataset.samples
    labels = [target for _, target in samples]
    image_ids = [Path(path).resolve().relative_to(test_root).as_posix() for path, _ in samples]
    reference_rows = read_json(args.reference_dir / "predictions.json")["samples"]
    if (image_ids != [row["image"] for row in reference_rows]
            or [classes[i] for i in labels] != [row["true_class"] for row in reference_rows]):
        raise ValueError("Test samples or labels differ from the reference evaluation")
    parent_predictions = [classes.index(row["parent_prediction"]) for row in reference_rows]
    sample_rows = [{"image": path, "true_class": classes[label], "predictions": {}}
                   for path, label in zip(image_ids, labels)]

    criterion = torch.nn.CrossEntropyLoss()
    rows = []
    for spec in fixed:
        manifest = read_json(spec["manifest"])
        payload = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
        if payload["config"] != manifest["config"] or payload["best"] != spec["best"]:
            raise ValueError(f"Checkpoint metadata differs from the manifest: {spec['checkpoint']}")
        name, seed = spec["model"], spec["seed"]
        model = create_model(name).to(DEVICE)
        model.load_state_dict(payload["state_dict"], strict=True)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
        best = spec["best"]
        if abs(val_acc - best["validation_accuracy"]) > 1e-12 or abs(val_loss - best["validation_loss"]) > 1e-7:
            raise ValueError(f"Validation results differ for {name} seed {seed}")
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        parameters = count_parameters(model)
        if flops != manifest["complexity"]["flops"] or parameters != manifest["complexity"]["parameters"]:
            raise ValueError(f"Model complexity differs for {name} seed {seed}")
        loss, accuracy, targets, predictions = evaluate(model, test_loader, criterion)
        if targets != labels:
            raise ValueError(f"Test label order differs for {name} seed {seed}")
        for row, prediction in zip(sample_rows, predictions):
            row["predictions"][f"{name}/seed_{seed}"] = classes[prediction]
        counts = paired_counts(labels, parent_predictions, predictions)
        counts["baseline_only_correct"] = counts.pop("pruned_only_correct")
        rows.append({**spec, "test_accuracy": accuracy, "test_correct": sum(a == b for a, b in zip(labels, predictions)),
                     "test_loss": loss, "macro_f1": f1_score(labels, predictions, labels=range(len(classes)),
                                                            average="macro", zero_division=0),
                     "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(classes))).tolist(),
                     "parameters": parameters["total"], "flops": flops, "paired_with_parent": counts})
        print(f"{name} seed={seed} test={accuracy:.4%} macro_f1={rows[-1]['macro_f1']:.6f}", flush=True)
        del model

    by_model = {name: summarize([row for row in rows if row["model"] == name]) for name in queue["config"]["models"]}
    write_json(args.output_dir / "predictions.json", {"samples": sample_rows})
    write_json(args.output_dir / "results.json", {
        "status": "complete", "dataset_provenance": data, "class_names": classes, "test_samples": len(labels),
        "baselines": rows, "baseline_summary": by_model, "unpruned_parent": reference["parent"],
        "pruned_runs": reference["pruned"], "pruned_summary": summarize(reference["pruned"]),
        "reference": str(reference_path), "predictions": "predictions.json",
    })


if __name__ == "__main__":
    main()
