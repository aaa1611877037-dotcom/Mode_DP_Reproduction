"""Check whether BatchNorm recalibration results depend on class-sorted batches."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from algorithms.group_genome import checkpoint_sha256, load_group_checkpoint
from diagnose_bn_recalibration import recalibrate
from diagnose_candidate_learning_rate import evaluate_metrics
from evaluate_deepening_test import get_eval_loader
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, set_seed


def evaluate_shuffled_calibration(model, train, val, criterion, seed):
    shuffled = DataLoader(
        train.dataset, batch_size=train.batch_size, shuffle=True,
        num_workers=train.num_workers, pin_memory=train.pin_memory,
        generator=torch.Generator().manual_seed(seed + 10_000),
    )
    recalibrate(model, shuffled)
    return evaluate_metrics(model, val, criterion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    config = trace["protocol"]
    reference_path = Path(config["reference"])
    if trace["status"] != "complete" or checkpoint_sha256(reference_path) != config["reference_sha256"]:
        raise ValueError("The completed trajectory study and its fixed-candidate source are required")
    if checkpoint_sha256(config["parent"]) != config["parent_sha256"]:
        raise ValueError("Parent checkpoint differs from the trajectory study")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    by_key = {(row["candidate"], row["seed"], row["rate"]): row for row in reference["runs"]}
    data = dataset_identity(config["dataset_provenance"]["path"])
    require_compatible(config["dataset_provenance"], data, "Calibration order comparison")
    train, _ = get_eval_loader("train", data["path"])
    val, _ = get_eval_loader("val", data["path"])
    criterion = torch.nn.CrossEntropyLoss()
    runs = []
    for trace_run in trace["runs"]:
        candidate, seed, rate = (trace_run["candidate"], trace_run["seed"], trace_run["rate"])
        reference_run = by_key[candidate, seed, rate]
        checkpoint = reference_run["checkpoint"]
        if not trace_run["reference_final_matches"] or checkpoint_sha256(checkpoint) != reference_run["checkpoint_sha256"]:
            raise ValueError(f"Final checkpoint differs from the matched trajectory: {checkpoint}")
        set_seed(seed)
        model, payload = load_group_checkpoint(config["parent"], checkpoint, DEVICE)
        require_compatible(payload["dataset_provenance"], data, "Final candidate checkpoint")
        if payload["genome"] != config["candidates"][candidate] or payload["seed"] != seed:
            raise ValueError(f"Candidate mask or seed differs: {checkpoint}")
        raw = evaluate_metrics(model, val, criterion)
        before = trace_run["epochs"][-1]
        if raw["accuracy"] != before["validation"]["accuracy"] or not isclose(
            raw["loss"], before["validation"]["loss"], abs_tol=1e-6, rel_tol=0
        ):
            raise ValueError(f"Reloaded validation score differs: {checkpoint}")
        shuffled_metrics = evaluate_shuffled_calibration(model, train, val, criterion, seed)
        sequential = before["validation_recalibrated_bn"]
        runs.append({
            "candidate": candidate, "seed": seed, "rate": rate, "checkpoint": checkpoint,
            "checkpoint_sha256": reference_run["checkpoint_sha256"], "validation": raw,
            "validation_sequential": sequential, "validation_shuffled": shuffled_metrics,
        })
        print(f"{candidate} seed={seed} lr={rate:g}: raw={raw['accuracy']:.2%} "
              f"sequential={sequential['accuracy']:.2%} shuffled={shuffled_metrics['accuracy']:.2%}", flush=True)
        del model, payload

    summary = []
    for candidate in config["candidates"]:
        for rate in config["rates"]:
            selected = [r for r in runs if r["candidate"] == candidate and r["rate"] == rate]
            summary.append({
                "candidate": candidate, "rate": rate,
                **{
                    key: {metric: mean(r[key][metric] for r in selected) for metric in ("accuracy", "loss")}
                    for key in ("validation", "validation_sequential", "validation_shuffled")
                },
            })
    result = {
        "status": "complete", "trace": str(args.trace), "trace_sha256": checkpoint_sha256(args.trace),
        "method": "end-of-epoch-3 checkpoints; reset BatchNorm running statistics only; "
                  "same unaugmented train data with shuffled batches (training seed + 10000)",
        "runs": runs, "summary": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write(args.output_dir / "results.json", lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))


if __name__ == "__main__":
    main()
