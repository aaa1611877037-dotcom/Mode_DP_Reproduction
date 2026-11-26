"""Compare the validation-selected unpruned and pruned retraining seeds."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import confusion_matrix, f1_score

from algorithms.group_genome import checkpoint_sha256, load_group_checkpoint
from compare_parent_pruned_test import paired_counts, write_json
from evaluate_baselines_new_split import read_json, summarize
from evaluate_deepening_test import evaluate, get_eval_loader
from profile_dynamic_model import count_parameters, profile_flops
from run_unpruned_retrain_control import MATCHED_FIELDS
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE


def by_seed(rows):
    indexed = {row["seed"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate seed in evaluation inputs")
    return indexed


def checkpoint_spec(run, expected_hash):
    manifest = read_json(run["manifest"])
    config = manifest["config"]
    if (run["status"] != "complete" or manifest["status"] != "complete"
            or manifest["completed_epochs"] != config["epochs"] or manifest["best"] != run["best"]
            or config["retrain_seed"] != run["seed"]):
        raise ValueError(f"Invalid completed retraining record: {run['manifest']}")
    checkpoint = manifest["best_final_checkpoint"]
    if checkpoint_sha256(checkpoint) != expected_hash:
        raise ValueError(f"Checkpoint differs from its recorded hash: {checkpoint}")
    return {"manifest": run["manifest"], "checkpoint": checkpoint,
            "checkpoint_sha256": expected_hash, "best": manifest["best"], "config": config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-progress", required=True, type=Path)
    parser.add_argument("--pruned-test-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    control = read_json(args.control_progress)
    reference_path = Path(control["config"]["reference_progress"])
    pruned = read_json(reference_path)
    test_reference = read_json(args.pruned_test_dir / "results.json")
    if any(record["status"] != "complete" for record in (control, pruned, test_reference)):
        raise ValueError("Both training queues and the reference test evaluation must be complete")
    data = dataset_identity(control["config"]["dataset_provenance"]["path"])
    require_compatible(control["config"]["dataset_provenance"], data, "Unpruned queue")
    require_compatible(test_reference["dataset_provenance"], data, "Pruned test reference")
    controls = by_seed(control["runs"])
    pruned_runs = by_seed(pruned["runs"])
    pruned_metrics = by_seed(test_reference["pruned"])
    if not controls or controls.keys() != pruned_runs.keys() or controls.keys() != pruned_metrics.keys():
        raise ValueError("Training queues and test reference must cover the same seeds")

    pairs = []
    for seed, run in controls.items():
        a = checkpoint_spec(run, run["checkpoint_sha256"])
        b = checkpoint_spec(pruned_runs[seed], pruned_metrics[seed]["checkpoint_sha256"])
        require_compatible(a["config"]["dataset_provenance"], data, "Matched retraining")
        if any(a["config"][field] != b["config"][field] for field in MATCHED_FIELDS):
            raise ValueError(f"Retraining settings differ for seed {seed}")
        if a["config"]["scope"] != "unpruned matched-budget control" or a["config"]["matched_knee"] != b["config"]["selected_knee"]:
            raise ValueError(f"Unexpected matched candidate for seed {seed}")
        pairs.append({"seed": seed, "unpruned": a, "pruned": b})

    prediction_path = args.pruned_test_dir / "predictions.json"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "protocol.json", {
        "control_progress": str(args.control_progress), "pruned_progress": str(reference_path),
        "dataset_provenance": data, "pairs": pairs, "pruned_predictions": str(prediction_path),
        "pruned_predictions_sha256": checkpoint_sha256(prediction_path),
        "metrics": ["test accuracy", "macro F1", "per-image paired correctness", "parameters", "Conv2d/Linear FLOPs"],
        "selection": "All validation-selected checkpoints were fixed before this test comparison",
    })

    val, val_classes = get_eval_loader("val", data["path"])
    test, classes = get_eval_loader("test", data["path"])
    if val_classes != classes or classes != test_reference["class_names"]:
        raise ValueError("Class order differs from the pruned evaluation")
    class_ids = range(len(classes))
    test_root = Path(data["path"]) / "test"
    samples = test.dataset.samples
    labels = [target for _, target in samples]
    image_ids = [Path(path).resolve().relative_to(test_root).as_posix() for path, _ in samples]
    reference_rows = read_json(prediction_path)["samples"]
    if (image_ids != [row["image"] for row in reference_rows]
            or [classes[i] for i in labels] != [row["true_class"] for row in reference_rows]):
        raise ValueError("Test IDs or labels differ from the pruned predictions")
    output_rows = [{"image": row["image"], "true_class": row["true_class"],
                    "unpruned_predictions": {}, "pruned_predictions": row["pruned_predictions"]}
                   for row in reference_rows]

    criterion = torch.nn.CrossEntropyLoss()
    comparisons = []
    for pair in pairs:
        seed = pair["seed"]
        spec = pair["unpruned"]
        parent = spec["config"]["parent"]
        model, payload = load_group_checkpoint(parent, spec["checkpoint"], DEVICE)
        if (payload["best"] != spec["best"] or payload["retrain_config"] != spec["config"]
                or not payload["genome"] or not all(gene == 1 for gene in payload["genome"])):
            raise ValueError(f"Unpruned checkpoint metadata differs for seed {seed}")
        val_loss, val_acc, _, _ = evaluate(model, val, criterion)
        best = spec["best"]
        if abs(val_acc - best["validation_accuracy"]) > 1e-12 or abs(val_loss - best["validation_loss"]) > 1e-7:
            raise ValueError(f"Validation metrics differ for seed {seed}")
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        params = count_parameters(model)["total"]
        if flops != test_reference["parent"]["flops"] or params != test_reference["parent"]["parameters"]:
            raise ValueError(f"Unpruned complexity differs from the parent for seed {seed}")
        loss, accuracy, targets, predictions = evaluate(model, test, criterion)
        if targets != labels:
            raise ValueError(f"Test label order differs for seed {seed}")
        prior = pruned_metrics[seed]
        pruned_predictions = [classes.index(row["pruned_predictions"][str(seed)]) for row in reference_rows]
        counts = paired_counts(labels, predictions, pruned_predictions)
        counts["unpruned_only_correct"] = counts.pop("parent_only_correct")
        if (abs((counts["both_correct"] + counts["pruned_only_correct"]) / len(labels) - prior["test_accuracy"]) > 1e-12
                or abs(f1_score(labels, pruned_predictions, labels=class_ids, average="macro", zero_division=0) - prior["macro_f1"]) > 1e-12):
            raise ValueError(f"Saved pruned predictions differ from the prior metrics for seed {seed}")
        for row, prediction in zip(output_rows, predictions):
            row["unpruned_predictions"][str(seed)] = classes[prediction]
        unpruned = {"test_accuracy": accuracy, "test_loss": loss, "parameters": params, "flops": flops,
                    "macro_f1": f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0),
                    "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).tolist()}
        comparisons.append({"seed": seed, "unpruned": unpruned,
                            "pruned": {k: prior[k] for k in ("test_accuracy", "macro_f1", "parameters", "flops")},
                            "pruned_minus_unpruned_accuracy": prior["test_accuracy"] - accuracy,
                            "paired_counts": counts})
        print(f"seed {seed}: unpruned {accuracy:.4%}, pruned {prior['test_accuracy']:.4%}, {counts}", flush=True)
        del model, payload

    differences = [row["pruned_minus_unpruned_accuracy"] for row in comparisons]
    write_json(args.output_dir / "predictions.json", {"samples": output_rows})
    write_json(args.output_dir / "results.json", {
        "status": "complete", "dataset_provenance": data, "test_samples": len(labels),
        "class_names": classes, "runs": comparisons,
        "unpruned_summary": summarize([row["unpruned"] for row in comparisons]),
        "pruned_summary": summarize([row["pruned"] for row in comparisons]),
        "pruned_minus_unpruned_accuracy": {"mean": mean(differences),
                                           "sample_sd": stdev(differences) if len(differences) > 1 else None},
        "scope": "Paired retraining seeds of one parent and one selected pruning mask on a fixed test split.",
    })


if __name__ == "__main__":
    main()
