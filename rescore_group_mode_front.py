"""Score the saved MODE front's unique masks with additional training seeds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from algorithms.group_genome import checkpoint_sha256, model_from_genome
from algorithms.mode_search import choose_knee, nondominated_fronts
from algorithms.multiseed_scoring import summarize_seed_scores
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unique_front(summary, evaluations):
    population = {row["name"]: row for row in summary["population"]}
    by_name = {row["name"]: row for row in evaluations}
    masks = {}
    for name in summary["pareto_front"]:
        row = population[name]
        canonical = by_name[row.get("cached_from", name)]
        if by_name[name] != row or any(row[key] != canonical[key] for key in ("genome", "objectives", "seed_runs")):
            raise ValueError(f"Front record differs from the evaluated candidate: {name}")
        mask = tuple(row["genome"])
        item = masks.setdefault(mask, {**canonical, "front_entries": []})
        if item["seed_runs"] != row["seed_runs"]:
            raise ValueError(f"Duplicate masks have different scoring records: {name}")
        item["front_entries"].append(name)
    return list(masks.values())


def score_candidates(candidates, runs, seeds):
    ranked = []
    for candidate in candidates:
        name = candidate["name"]
        group = [row for row in runs if row["candidate"] == name and row["seed"] in seeds]
        if {row["seed"] for row in group} != set(seeds):
            raise ValueError(f"Missing score for {name}, seeds={seeds}")
        score = summarize_seed_scores(group)
        ranked.append({
            "name": name, **score, "objectives": [1 - score["validation_accuracy"], score["flops"]],
            "accuracy_by_seed": {str(row["seed"]): row["validation_accuracy"] for row in group},
        })
    ranked.sort(key=lambda row: (-row["validation_accuracy"], row["name"]))
    return {
        "seeds": seeds, "ranking": ranked,
        "pareto_front": [ranked[i]["name"] for i in nondominated_fronts(ranked)[0]],
        "knee": ranked[choose_knee(ranked)]["name"],
    }


def train_candidate(parent, candidate, seed, config, output):
    started = perf_counter()
    model, genome = model_from_genome(parent, candidate["genome"])
    model.to(DEVICE)
    set_seed(seed)
    train, val = get_dataloaders(seed=seed, data_dir=config["dataset_provenance"]["path"])
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    history = []
    for epoch in range(1, config["epochs"] + 1):
        loss, accuracy = train_one_epoch(model, train, criterion, optimizer, DEVICE)
        history.append({"epoch": epoch, "train_loss": loss, "train_accuracy": accuracy})
    loss, accuracy = evaluate(model, val, criterion, DEVICE)
    _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
    if flops != candidate["flops"] or sum(p.numel() for p in model.parameters()) != candidate["parameters"]:
        raise ValueError(f"Restored candidate dimensions differ: {candidate['name']}")
    path = output / "checkpoints" / f"{candidate['name']}_seed_{seed}.pth"
    payload = {
        "source_sha256": config["parent_sha256"], "dataset_provenance": config["dataset_provenance"],
        "genome": genome.tolist(), "seed": seed,
        "state_dict": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
    }
    atomic_write(path, lambda temp: torch.save(payload, temp))
    return {
        "candidate": candidate["name"], "seed": seed, "source": "new fixed-mask training",
        "validation_accuracy": accuracy, "validation_loss": loss, "flops": flops, "history": history,
        "checkpoint": str(path), "checkpoint_sha256": checkpoint_sha256(path),
        "candidate_wall_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config_path = args.search_dir / "config.json"
    summary_path = args.search_dir / "summary.json"
    evaluations_path = args.search_dir / "evaluations.json"
    source_config, search_summary = read(config_path), read(summary_path)
    original_seeds = source_config["evaluation_seeds_resolved"]
    if (search_summary["status"] != "complete" or search_summary["scoring_seeds"] != original_seeds
            or not search_summary["pareto_front"]):
        raise ValueError("Expected a completed search with a scored Pareto front")
    if (len(args.seeds) != len(set(args.seeds)) or set(args.seeds) & set(original_seeds)
            or any(not 0 <= seed < 2**32 for seed in args.seeds)):
        parser.error("Additional seeds must be valid, distinct and absent from the search scoring seeds")
    parent_path = source_config["checkpoint"]
    parent_hash = checkpoint_sha256(parent_path)
    if parent_hash != source_config["source_sha256"]:
        raise ValueError("Parent checkpoint hash differs from the search")
    provenance = dataset_identity(source_config["data_dir"])
    require_compatible(source_config["dataset_provenance"], provenance, "Search")
    parent, payload = load_mode_dp_checkpoint(parent_path, "cpu")
    require_compatible(payload.get("extra", {}).get("dataset_provenance"), provenance, "Parent checkpoint")
    runtime = {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(DEVICE),
               "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None}
    if runtime != source_config["runtime"]:
        raise ValueError("Runtime differs from the source search")

    front = unique_front(search_summary, read(evaluations_path))
    candidates = [
        {**{key: row[key] for key in ("name", "genome", "front_entries", "parameters")},
         "flops": row["objectives"][1]}
        for row in front
    ]
    original = [
        {**run, "candidate": row["name"], "source": "original search"}
        for row in front for run in row["seed_runs"]
    ]
    protocol = {
        "search_dir": str(args.search_dir), "search_config_sha256": checkpoint_sha256(config_path),
        "search_summary_sha256": checkpoint_sha256(summary_path), "search_evaluations_sha256": checkpoint_sha256(evaluations_path),
        "parent": parent_path, "parent_sha256": parent_hash, "dataset_provenance": provenance, "runtime": runtime,
        "original_seeds": original_seeds, "additional_seeds": args.seeds, "epochs": source_config["epochs"],
        "learning_rate": source_config["lr"], "original_knee": search_summary["selected_knee"],
        "candidates": candidates, "preference": [1, 2],
        "training": "each mask starts from the deepened parent; fresh plain SGD; final-epoch validation",
        "model_splits": ["train", "val"],
    }
    path = args.output_dir / "results.json"

    def save():
        atomic_write(path, lambda temp: temp.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    if args.resume:
        result = read(path)
        if result["protocol"] != protocol:
            raise ValueError("Resume protocol changed")
        if [row for row in result["runs"] if row["source"] == "original search"] != original:
            raise ValueError("Saved original scores differ from the source search")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "checkpoints").mkdir()
        result = {"status": "running", "protocol": protocol, "runs": original}
        save()

    for row in result["runs"]:
        if checkpoint_sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs: {row['checkpoint']}")
    candidate_names = [row["name"] for row in candidates]
    expected = {(name, seed) for name in candidate_names for seed in original_seeds + args.seeds}
    done = {(row["candidate"], row["seed"]) for row in result["runs"]}
    original_expected = {(name, seed) for name in candidate_names for seed in original_seeds}
    if len(done) != len(result["runs"]) or not original_expected <= done <= expected:
        raise ValueError("Saved runs contain duplicated, missing or unexpected conditions")
    for candidate in candidates:
        for seed in args.seeds:
            if (candidate["name"], seed) in done:
                continue
            run = train_candidate(parent, candidate, seed, protocol, args.output_dir)
            result["runs"].append(run)
            save()
            print(f"{candidate['name']} seed={seed}: {run['validation_accuracy']:.4%} "
                  f"({run['flops'] / 1e9:.4f} GFLOPs)", flush=True)

    result["comparison"] = {
        "original_seeds": score_candidates(candidates, result["runs"], original_seeds),
        "additional_seeds": score_candidates(candidates, result["runs"], args.seeds),
        "all_seeds": score_candidates(candidates, result["runs"], original_seeds + args.seeds),
        "by_seed": {str(seed): score_candidates(candidates, result["runs"], [seed]) for seed in original_seeds + args.seeds},
    }
    result["status"] = "complete"
    save()
    print(f"Complete: {path}", flush=True)


if __name__ == "__main__":
    main()
