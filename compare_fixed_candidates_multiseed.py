"""Paired fixed-genome, fixed-epoch candidate scoring; no test evaluation.

Reuses verified seed-42 scores from two completed pilots and trains seeds 52
and 62 from the original parent. Progress is saved after each completed run.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.nn as nn

from algorithms.group_genome import checkpoint_sha256, model_from_genome
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch


ROOT = Path("experiments/paper_mode_dp/split_exact_groups_20261121")
PILOTS = {"0.01": ROOT / "paper_lr_pilot_seed42_20261121",
          "0.0001": ROOT / "low_lr_paired_pilot_seed42_20261123"}
NAMES = [f"g000_i{i:03d}" for i in range(4)]


def write_json(path, obj):
    atomic_write(path, lambda p: p.write_text(json.dumps(obj, indent=2), encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configs, sources, rows = {}, {}, {}
    for rate, folder in PILOTS.items():
        configs[rate] = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if json.loads((folder / "summary.json").read_text(encoding="utf-8"))["status"] != "complete":
            raise ValueError("Pilot must be complete")
        sources[rate] = json.loads((folder / "evaluations.json").read_text(encoding="utf-8"))
        rows[rate] = {r["name"]: r for r in sources[rate] if r["name"] in NAMES}
        c = configs[rate]
        if len(rows[rate]) != 4 or c["lr"] != float(rate) or c["epochs"] != 3 or c["seed"] != 42 or c["evaluation_seeds_resolved"] != [42]:
            raise ValueError("Pilot protocol or initial candidate set differs")
    a, b = configs.values()
    for key in ("source_sha256", "dataset_provenance", "seed", "epochs", "population", "generations",
                "keep_probability", "f0", "cr", "binarization", "training", "scoring", "runtime"):
        if a[key] != b[key]:
            raise ValueError(f"Pilot configuration mismatch: {key}")
    if any(rows["0.01"][n]["genome"] != rows["0.0001"][n]["genome"] for n in NAMES):
        raise ValueError("Initial masks differ")
    provenance = dataset_identity(a["data_dir"])
    require_compatible(a["dataset_provenance"], provenance, "Pilot")
    parent, parent_payload = load_mode_dp_checkpoint(a["checkpoint"], "cpu")
    require_compatible(parent_payload.get("extra", {}).get("dataset_provenance"), provenance, "Parent")
    if checkpoint_sha256(a["checkpoint"]) != a["source_sha256"]:
        raise ValueError("Parent checkpoint hash mismatch")
    config = {"parent": a["checkpoint"], "parent_sha256": a["source_sha256"],
              "dataset_provenance": provenance, "data_dir": a["data_dir"],
              "training_seeds": [42, 52, 62], "rates": [0.01, 0.0001], "epochs": 3,
              "candidate_names": NAMES, "seed_42_sources": {k: str(v) for k, v in PILOTS.items()},
              "scope": "fixed initial population; same parent and dataset split; final epoch validation only",
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(DEVICE),
                          "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None}}
    if config["runtime"] != a["runtime"]:
        raise ValueError("Runtime differs from the seed-42 source pilots")
    out = Path(args.output_dir)
    if args.resume:
        data = json.loads((out / "results.json").read_text(encoding="utf-8"))
        if data["config"] != config:
            raise ValueError("Config, parent, dataset or runtime changed")
        for run in data["runs"]:
            if checkpoint_sha256(run["checkpoint"]) != run["checkpoint_sha256"]:
                raise ValueError("Saved checkpoint changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "checkpoints").mkdir()
        data = {"status": "running", "config": config, "candidates":
                [{"name": n, "genome": rows["0.01"][n]["genome"]} for n in NAMES], "runs": []}
        for rate in PILOTS:
            for name in NAMES:
                r = rows[rate][name]
                seed_run = r["seed_runs"][0]
                if seed_run["seed"] != 42 or checkpoint_sha256(seed_run["checkpoint"]) != seed_run["checkpoint_sha256"]:
                    raise ValueError("Seed-42 source checkpoint mismatch")
                data["runs"].append({"rate": float(rate), "candidate": name, **seed_run,
                                     "candidate_wall_seconds": r["candidate_wall_seconds"],
                                     "source": "previous paired pilot"})
        write_json(out / "results.json", data)
    done = {(r["rate"], r["candidate"], r["seed"]) for r in data["runs"]}
    for rate in (0.01, 0.0001):
        for name in NAMES:
            for seed in (52, 62):
                if (rate, name, seed) in done:
                    continue
                started = time.perf_counter()
                model, genome = model_from_genome(parent, rows[str(rate)][name]["genome"])
                model = model.to(DEVICE)
                set_seed(seed)
                train, val = get_dataloaders(seed=seed, data_dir=a["data_dir"])
                loss_fn = nn.CrossEntropyLoss()
                optimizer = torch.optim.SGD(model.parameters(), lr=rate)
                history = []
                for epoch in range(1, 4):
                    train_loss, train_acc = train_one_epoch(model, train, loss_fn, optimizer, DEVICE)
                    history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc})
                loss, acc = evaluate(model, val, loss_fn, DEVICE)
                _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
                expected_flops = rows[str(rate)][name]["objectives"][1]
                if flops != expected_flops:
                    raise ValueError("FLOPs differ from source candidate")
                path = out / "checkpoints" / f"{name}_lr{rate}_seed{seed}.pth"
                payload = {"source_sha256": config["parent_sha256"], "dataset_provenance": provenance,
                           "genome": genome.tolist(), "seed": seed, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
                atomic_write(path, lambda p: torch.save(payload, p))
                data["runs"].append({"rate": rate, "candidate": name, "seed": seed, "validation_accuracy": acc,
                                     "validation_loss": loss, "flops": flops, "checkpoint": str(path),
                                     "checkpoint_sha256": checkpoint_sha256(path), "history": history,
                                     "candidate_wall_seconds": time.perf_counter() - started, "source": "new run"})
                write_json(out / "results.json", data)
                print(f"{rate:g} {name} seed={seed} val={acc:.4%}", flush=True)
                del model, optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    data["aggregate"] = []
    for rate in (0.01, 0.0001):
        for name in NAMES:
            group = [r for r in data["runs"] if r["rate"] == rate and r["candidate"] == name]
            if {r["seed"] for r in group} != {42, 52, 62} or len(group) != 3:
                raise ValueError("Missing or duplicated runs")
            values = [r["validation_accuracy"] for r in group]
            data["aggregate"].append({"rate": rate, "candidate": name, "mean": statistics.mean(values),
                                      "sample_std": statistics.stdev(values), "flops": group[0]["flops"],
                                      "by_seed": {str(r["seed"]): r["validation_accuracy"] for r in group}})
    data["status"] = "complete"
    write_json(out / "results.json", data)
    print("Completed paired candidate scoring", flush=True)


if __name__ == "__main__":
    main()
