"""Compare candidate rankings and MODE objectives before and after BN recalibration."""

import argparse
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from algorithms.group_genome import checkpoint_sha256, load_group_checkpoint
from algorithms.mode_search import choose_knee, nondominated_fronts
from compare_candidate_bn_calibration_order import evaluate_shuffled_calibration
from diagnose_candidate_learning_rate import evaluate_metrics
from evaluate_deepening_test import get_eval_loader
from profile_dynamic_model import profile_flops
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE, set_seed


PREFERENCE = (1, 2)


def compare_objectives(runs, genomes, seeds):
    comparison = {}
    for score in ("original", "recalibrated"):
        candidates = []
        for name in genomes:
            rows = [row for row in runs if row["candidate"] == name and row["seed"] in seeds]
            accuracy = [row[score]["accuracy"] for row in rows]
            flops = rows[0]["flops"]
            average = mean(accuracy)
            candidates.append({
                "name": name, "objectives": [1 - average, flops],
                "mean_accuracy": average, "accuracy_sample_sd": stdev(accuracy) if len(accuracy) > 1 else None,
                "mean_loss": mean(row[score]["loss"] for row in rows), "flops": flops,
            })
        candidates.sort(key=lambda row: (-row["mean_accuracy"], row["name"]))
        comparison[score] = {
            "ranking": candidates,
            "pareto": [candidates[i]["name"] for i in nondominated_fronts(candidates)[0]],
            "knee": candidates[choose_knee(candidates, preference=PREFERENCE)]["name"],
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    config = reference["config"]
    genomes = {row["name"]: row["genome"] for row in reference["candidates"]}
    seeds, rates = config["training_seeds"], config["rates"]
    runs = sorted(reference["runs"], key=lambda row: (-row["rate"], row["candidate"], row["seed"]))
    keys = {(row["candidate"], row["seed"], row["rate"]) for row in runs}
    if (reference["status"] != "complete" or config["epochs"] != 3
            or len(genomes) != len(reference["candidates"])
            or len(keys) != len(runs) or keys != set(product(genomes, seeds, rates))):
        raise ValueError("Expected a complete fixed-candidate comparison with one run per condition")
    for name in genomes:
        if len({row["flops"] for row in runs if row["candidate"] == name}) != 1:
            raise ValueError(f"FLOPs differ for the same candidate: {name}")
    data = dataset_identity(config["data_dir"])
    require_compatible(config["dataset_provenance"], data, "Fixed-candidate reference")
    parent = config["parent"]
    if checkpoint_sha256(parent) != config["parent_sha256"]:
        raise ValueError("Parent checkpoint differs from the fixed-candidate reference")

    train, _ = get_eval_loader("train", data["path"])
    val, _ = get_eval_loader("val", data["path"])
    criterion = torch.nn.CrossEntropyLoss()
    output = args.output_dir / "results.json"
    result = {
        "status": "running",
        "protocol": {
            "reference": str(args.reference), "reference_sha256": checkpoint_sha256(args.reference),
            "parent": parent, "parent_sha256": config["parent_sha256"], "dataset_provenance": data,
            "candidate_masks": genomes, "training_seeds": seeds, "rates": rates, "checkpoint_epoch": 3,
            "calibration": "reset only BatchNorm running statistics; cumulative batch averaging "
                           "on unaugmented training images shuffled with training seed plus 10000",
            "objectives": ["one minus mean validation accuracy", "counted Conv2d/Linear FLOPs"],
            "knee_preference": list(PREFERENCE), "model_splits": ["train", "val"],
            "device": str(DEVICE), "torch": str(torch.__version__),
        },
        "runs": [],
    }

    def save():
        atomic_write(output, lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    if args.resume:
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved["protocol"] != result["protocol"]:
            raise ValueError("Resume protocol differs")
        result["runs"] = saved["runs"]
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        save()
    completed = {(r["candidate"], r["seed"], r["rate"]): r for r in result["runs"]}
    if len(completed) != len(result["runs"]) or not completed.keys() <= keys:
        raise ValueError("Resume data contains duplicated or unexpected runs")
    for row in runs:
        name, seed, rate = row["candidate"], row["seed"], row["rate"]
        checkpoint = row["checkpoint"]
        if checkpoint_sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"Candidate checkpoint hash differs: {checkpoint}")
        if (name, seed, rate) in completed:
            previous = completed[name, seed, rate]
            if (previous["checkpoint"] != checkpoint or previous["checkpoint_sha256"] != row["checkpoint_sha256"]
                    or previous["flops"] != row["flops"]
                    or previous["original"]["accuracy"] != row["validation_accuracy"]
                    or not isclose(previous["original"]["loss"], row["validation_loss"], abs_tol=1e-6, rel_tol=0)):
                raise ValueError(f"Saved checkpoint or its score differs: {checkpoint}")
            continue
        set_seed(seed)
        model, payload = load_group_checkpoint(parent, checkpoint, DEVICE)
        require_compatible(payload["dataset_provenance"], data, "Candidate checkpoint")
        if payload["genome"] != genomes[name] or payload["seed"] != seed:
            raise ValueError(f"Candidate mask or seed differs: {checkpoint}")
        raw = evaluate_metrics(model, val, criterion)
        if raw["accuracy"] != row["validation_accuracy"] or not isclose(
            raw["loss"], row["validation_loss"], abs_tol=1e-6, rel_tol=0
        ):
            raise ValueError(f"Reloaded validation score differs: {checkpoint}")
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        if flops != row["flops"]:
            raise ValueError(f"Reloaded candidate FLOPs differ: {checkpoint}")
        parameters = [p.detach().clone() for p in model.parameters()]
        started = perf_counter()
        recalibrated = evaluate_shuffled_calibration(model, train, val, criterion, seed)
        if any(not torch.equal(saved, current) for saved, current in zip(parameters, model.parameters(), strict=True)):
            raise RuntimeError("BatchNorm recalibration changed a trainable parameter")
        result["runs"].append({
            "candidate": name, "seed": seed, "rate": rate, "checkpoint": checkpoint,
            "checkpoint_sha256": row["checkpoint_sha256"], "flops": flops,
            "original": raw, "recalibrated": recalibrated,
            "calibration_and_validation_seconds": perf_counter() - started,
        })
        save()
        print(f"{name} lr={rate:g} seed={seed}: {raw['accuracy']:.2%} -> "
              f"{recalibrated['accuracy']:.2%}", flush=True)
        del model, payload, parameters

    result["comparisons"] = []
    for rate in rates:
        branch = [row for row in result["runs"] if row["rate"] == rate]
        result["comparisons"].append({
            "rate": rate, "across_seeds": compare_objectives(branch, genomes, seeds),
            "by_seed": {str(seed): compare_objectives(branch, genomes, [seed]) for seed in seeds},
        })
    result["status"] = "complete"
    save()
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
