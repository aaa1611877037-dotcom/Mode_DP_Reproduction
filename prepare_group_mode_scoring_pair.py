"""Seed paired four-mask MODE searches with verified saved initial scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from algorithms.group_genome import checkpoint_sha256
from algorithms.multiseed_scoring import summarize_seed_scores
from algorithms.structured_pruning import repair_genome
from utils.dataset_provenance import dataset_identity, require_compatible


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--fixed-scores", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = read(args.pilot / "config.json")
    single_seeds = config["evaluation_seeds_resolved"]
    fixed = read(args.fixed_scores)
    source = fixed["config"]
    all_seeds = source["training_seeds"]
    if (read(args.pilot / "summary.json")["status"] != "complete"
            or fixed["status"] != "complete" or config["population"] != 4
            or source["parent_sha256"] != config["source_sha256"]
            or checkpoint_sha256(config["checkpoint"]) != config["source_sha256"]
            or source["epochs"] != config["epochs"] or config["lr"] not in source["rates"]
            or single_seeds != [config["seed"]] or not set(single_seeds) < set(all_seeds)
            or source["runtime"] != config["runtime"] or config["binarization"] != "floor_clip"):
        raise ValueError("The initial score sources do not match the paired search protocol")
    data = dataset_identity(config["data_dir"])
    require_compatible(config["dataset_provenance"], data, "Pilot")
    require_compatible(source["dataset_provenance"], data, "Fixed scores")
    initial = read(args.pilot / "evaluations.json")[:config["population"]]
    initial_masks = {row["name"]: row["genome"] for row in fixed["candidates"]}
    by_seed = {}
    for row in fixed["runs"]:
        if row["rate"] == config["lr"]:
            key = (row["candidate"], row["seed"])
            if key in by_seed:
                raise ValueError(f"Duplicate source score: {key}")
            by_seed[key] = row

    width = config["gene_count"]
    sizes = config["group_sizes"] + config["hidden_sizes"]
    rng = np.random.default_rng(config["seed"])
    for index, row in enumerate(initial):
        mask = np.ones(width, dtype=np.uint8) if index == 0 else np.asarray(
            rng.random(width) < config["keep_probability"], dtype=np.uint8
        )
        if row["genome"] != repair_genome(mask, sizes).tolist() or row["genome"] != initial_masks[row["name"]]:
            raise ValueError(f"Initial mask differs: {row['name']}")
        for seed in all_seeds:
            score = by_seed[row["name"], seed]
            if score["flops"] != row["objectives"][1] or checkpoint_sha256(score["checkpoint"]) != score["checkpoint_sha256"]:
                raise ValueError(f"Initial score checkpoint differs: {row['name']}, seed={seed}")
            payload = torch.load(score["checkpoint"], map_location="cpu", weights_only=True)
            if payload["genome"] != row["genome"] or payload["seed"] != seed or payload["source_sha256"] != config["source_sha256"]:
                raise ValueError(f"Initial score provenance differs: {row['name']}, seed={seed}")
            require_compatible(payload["dataset_provenance"], data, "Initial score checkpoint")
        saved = row["seed_runs"][0]
        matches = by_seed[row["name"], single_seeds[0]]
        if any(saved[key] != matches[key] for key in saved):
            raise ValueError(f"Single-seed pilot score differs: {row['name']}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    branches = {"single": single_seeds, "multi": all_seeds}
    save(args.output_dir / "protocol.json", {
        "pilot": str(args.pilot), "fixed_scores": str(args.fixed_scores),
        "fixed_scores_sha256": checkpoint_sha256(args.fixed_scores), "branches": branches,
        "generations": 2, "initial_candidates": [row["name"] for row in initial],
        "initial_seconds": "historical measured per-seed times; current process wall time starts after initialization",
    })
    for branch, seeds in branches.items():
        path = args.output_dir / branch
        path.mkdir()
        (path / "checkpoints").mkdir()
        (path / "seed_results").mkdir()
        save(path / "config.json", {
            **config, "output_dir": path.as_posix(), "generations": 2,
            "evaluation_seeds": seeds, "evaluation_seeds_resolved": seeds,
            "reuse_duplicate_genomes": True,
        })
        evaluated = []
        for row in initial:
            source_runs = [by_seed[row["name"], seed] for seed in seeds]
            runs = [{key: run[key] for key in row["seed_runs"][0]} for run in source_runs]
            score = summarize_seed_scores(runs)
            record = {
                **row, **{key: value for key, value in score.items() if key != "flops"},
                "objectives": [1 - score["validation_accuracy"], score["flops"]],
                "seed_runs": runs,
                "candidate_wall_seconds": sum(run["candidate_wall_seconds"] for run in source_runs),
            }
            evaluated.append(record)
            save(path / "seed_results" / f"{row['name']}.json", runs)
        save(path / "evaluations.json", evaluated)
        paused = {
            "version": 1, "status": "paused", "phase": "initial", "generation": 0,
            "population": [row["name"] for row in initial], "children": [], "records": evaluated,
            "generations": [], "rng": rng.bit_generator.state,
            "rounding_rng": np.random.default_rng(config["seed"] + 1_000_000).bit_generator.state,
        }
        save(path / "search_state.json", paused)
        save(path / "paused_search_state.json", paused)
        print(f"{branch}: prepared {len(evaluated)} verified initial masks with seeds {seeds}")


if __name__ == "__main__":
    main()
