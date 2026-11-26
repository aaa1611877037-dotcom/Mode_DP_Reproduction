"""Trace paired MODE candidate training and test BatchNorm recalibration on copies."""

import argparse
from copy import deepcopy
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch

from algorithms.group_genome import checkpoint_sha256, model_from_genome
from diagnose_bn_recalibration import recalibrate
from evaluate_deepening_test import get_eval_loader
from models.paper_mode_dp import load_mode_dp_checkpoint
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, evaluate, get_dataloaders, set_seed, train_one_epoch


CANDIDATES = ("g000_i000", "g000_i002")


def evaluate_metrics(model, loader, criterion):
    loss, accuracy = evaluate(model, loader, criterion, DEVICE)
    return {"loss": loss, "accuracy": accuracy}


def trace_run(parent, genome, reference, data_dir):
    seed, rate = reference["seed"], reference["rate"]
    model, _ = model_from_genome(parent, genome)
    model = model.to(DEVICE)
    set_seed(seed)
    train, val = get_dataloaders(seed=seed, data_dir=data_dir)
    calibration, _ = get_eval_loader("train", data_dir)
    # DataLoader iterator creation consumes a random number even without shuffling.
    # Isolate these iterators so extra measurements preserve the training stream.
    val.generator = torch.Generator().manual_seed(seed)
    calibration.generator = torch.Generator().manual_seed(seed)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    before = evaluate_metrics(model, val, criterion)
    epochs = []
    for expected in reference["history"]:
        train_loss, train_accuracy = train_one_epoch(model, train, criterion, optimizer, DEVICE)
        raw = evaluate_metrics(model, val, criterion)
        calibration_model = deepcopy(model)
        recalibrate(calibration_model, calibration)
        calibrated = evaluate_metrics(calibration_model, val, criterion)
        del calibration_model
        row = {
            "epoch": expected["epoch"], "train_loss": train_loss, "train_accuracy": train_accuracy,
            "validation": raw, "validation_recalibrated_bn": calibrated,
            "reference_train_matches": (
                train_accuracy == expected["train_accuracy"]
                and isclose(train_loss, expected["train_loss"], rel_tol=0, abs_tol=1e-6)
            ),
        }
        epochs.append(row)
        print(f"{reference['candidate']} seed={seed} lr={rate:g} epoch={row['epoch']}: "
              f"train={train_accuracy:.2%} val={raw['accuracy']:.2%} "
              f"val_recalibrated={calibrated['accuracy']:.2%}", flush=True)

    final = epochs[-1]["validation"]
    return {
        "candidate": reference["candidate"], "seed": seed, "rate": rate,
        "before": before, "epochs": epochs,
        "reference_final": {"loss": reference["validation_loss"], "accuracy": reference["validation_accuracy"]},
        "reference_final_matches": (
            final["accuracy"] == reference["validation_accuracy"]
            and isclose(final["loss"], reference["validation_loss"], rel_tol=0, abs_tol=1e-6)
        ),
    }


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.reference.read_text(encoding="utf-8"))
    source_config = source["config"]
    seeds, rates = source_config["training_seeds"], source_config["rates"]
    if source["status"] != "complete" or source_config["epochs"] != 3 or sorted(rates) != [0.0001, 0.01]:
        raise ValueError("Expected a completed three-epoch fixed-candidate comparison at both rates")
    genomes = {r["name"]: r["genome"] for r in source["candidates"] if r["name"] in CANDIDATES}
    if set(genomes) != set(CANDIDATES) or not all(genomes["g000_i000"]) or all(genomes["g000_i002"]):
        raise ValueError("Expected the all-channel and pruned masks from the reference")
    expected_runs = [(candidate, seed, rate) for candidate in CANDIDATES for seed in seeds for rate in rates]
    selected = [r for r in source["runs"] if r["candidate"] in CANDIDATES]
    reference = {(r["candidate"], r["seed"], r["rate"]): r for r in selected}
    if (len(selected) != len(expected_runs) or set(reference) != set(expected_runs)
            or any([e["epoch"] for e in r["history"]] != [1, 2, 3] for r in selected)):
        raise ValueError("Reference does not cover all paired runs and epochs")

    data = dataset_identity(source_config["data_dir"])
    require_compatible(source_config["dataset_provenance"], data, "Fixed-candidate reference")
    parent_path = source_config["parent"]
    parent_hash = checkpoint_sha256(parent_path)
    if parent_hash != source_config["parent_sha256"]:
        raise ValueError("Parent checkpoint differs from the reference")
    parent, payload = load_mode_dp_checkpoint(parent_path, "cpu")
    require_compatible(payload.get("extra", {}).get("dataset_provenance"), data, "Parent checkpoint")
    runtime = {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(DEVICE),
               "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None}
    if runtime != source_config["runtime"]:
        raise ValueError("Runtime differs from the fixed-candidate reference")
    protocol = {
        "reference": str(args.reference), "reference_sha256": checkpoint_sha256(args.reference),
        "parent": parent_path, "parent_sha256": parent_hash, "dataset_provenance": data,
        "runtime": runtime, "candidates": genomes, "seeds": seeds, "rates": rates, "epochs": 3,
        "optimizer": "SGD without momentum or weight decay, cross-entropy loss",
        "calibration": "copy of the epoch model; reset only BatchNorm running statistics; "
                       "cumulative batch averaging on one unaugmented training pass",
        "model_splits": ["train", "val"],
    }
    output = args.output_dir / "results.json"
    if args.resume:
        result = json.loads(output.read_text(encoding="utf-8"))
        if result["protocol"] != protocol:
            raise ValueError("Resume protocol differs")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        result = {"status": "running", "protocol": protocol, "runs": []}
        atomic_write(output, lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    done = {(r["candidate"], r["seed"], r["rate"]) for r in result["runs"]}
    if len(done) != len(result["runs"]) or not done.issubset(reference):
        raise ValueError("Resume data contains duplicated or unexpected runs")
    for key in expected_runs:
        if key in done:
            continue
        row = trace_run(parent, genomes[key[0]], reference[key], data["path"])
        result["runs"].append(row)
        atomic_write(output, lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    result["summary"] = []
    for candidate in CANDIDATES:
        for rate in rates:
            runs = [r for r in result["runs"] if r["candidate"] == candidate and r["rate"] == rate]
            epochs = []
            for measurements in zip(*(r["epochs"] for r in runs), strict=True):
                raw = [r["validation"]["accuracy"] for r in measurements]
                calibrated = [r["validation_recalibrated_bn"]["accuracy"] for r in measurements]
                epochs.append({
                    "epoch": measurements[0]["epoch"],
                    "mean_train_accuracy": mean(r["train_accuracy"] for r in measurements),
                    "mean_train_loss": mean(r["train_loss"] for r in measurements),
                    "mean_validation_accuracy": mean(raw),
                    "mean_validation_loss": mean(r["validation"]["loss"] for r in measurements),
                    "validation_accuracy_sample_sd": stdev(raw) if len(raw) > 1 else None,
                    "mean_recalibrated_accuracy": mean(calibrated),
                    "mean_recalibrated_loss": mean(r["validation_recalibrated_bn"]["loss"] for r in measurements),
                    "recalibrated_accuracy_delta": mean(b - a for a, b in zip(raw, calibrated, strict=True)),
                })
            result["summary"].append({
                "candidate": candidate, "rate": rate,
                "mean_accuracy_before": mean(r["before"]["accuracy"] for r in runs), "epochs": epochs,
            })
    result["status"] = "complete"
    atomic_write(output, lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))
    print(f"Complete in {perf_counter() - started:.1f}s: {output}", flush=True)


if __name__ == "__main__":
    main()
