"""Compare MODE search-time multi-seed scoring with rescoring a single-seed front."""

import argparse
import json
from math import isclose
from pathlib import Path

import torch

from algorithms.group_genome import checkpoint_sha256
from algorithms.multiseed_scoring import summarize_seed_scores
from audit_group_mode_trajectory import audit
from models.paper_mode_dp import load_mode_dp_checkpoint
from rescore_group_mode_front import score_candidates, train_candidate, unique_front
from utils.atomic_io import atomic_write


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    atomic_write(path, lambda temp: temp.write_text(json.dumps(data, indent=2), encoding="utf-8"))


def evaluations_by_mask(rows):
    return {
        (tuple(row["genome"]), run["seed"]): run
        for row in rows if "cached_from" not in row for run in row["seed_runs"]
    }


def verify_shared_scores(first, second):
    shared = first.keys() & second.keys()
    for key in shared:
        left, right = first[key], second[key]
        if (left["validation_accuracy"] != right["validation_accuracy"] or left["flops"] != right["flops"]
                or not isclose(left["validation_loss"], right["validation_loss"], rel_tol=0, abs_tol=1e-6)):
            raise ValueError("The same mask and seed yielded different validation scores")
        if left["checkpoint"] != right["checkpoint"]:
            a = torch.load(left["checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
            b = torch.load(right["checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
            if a.keys() != b.keys() or any(not torch.equal(a[name], b[name]) for name in a):
                raise ValueError("The same mask and seed yielded different checkpoint tensors")
    return len(shared)


def run_cost(records, count_initial, reruns, wall_seconds):
    initial = records[:count_initial]
    fresh = [row for row in records if "cached_from" not in row]
    paths = {run["checkpoint"] for row in fresh for run in row["seed_runs"]}
    paths.update(row["checkpoint"] for row in reruns)
    historical = sum(len(row["seed_runs"]) for row in initial)
    search = sum(len(row["seed_runs"]) for row in fresh)
    return {
        "search_slots": len(records), "search_cache_hits": len(records) - len(fresh),
        "search_trainings": search, "front_rescore_trainings": len(reruns),
        "strategy_trainings": search + len(reruns), "historical_initial_trainings": historical,
        "new_trainings": search + len(reruns) - historical, "wall_seconds_excluding_initialization": wall_seconds,
        "checkpoint_bytes": sum(Path(path).stat().st_size for path in paths),
    }


def independent_knees(root, config, choices, seeds):
    if not seeds:
        return None
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Check seeds must be distinct, valid seeds")
    directory = root / "independent_knees"
    directory.mkdir(exist_ok=True)
    (directory / "checkpoints").mkdir(exist_ok=True)
    path = directory / "results.json"
    by_mask = {}
    source = {}
    for branch, row in choices.items():
        record = {**row, "name": f"{branch}_{row['name']}"}
        item = by_mask.setdefault(tuple(record["genome"]), record)
        source[branch] = item["name"]
    candidates = list(by_mask.values())
    protocol = {"seeds": seeds, "candidates": candidates, "policy_candidates": source,
                "parent_sha256": config["parent_sha256"], "dataset_provenance": config["dataset_provenance"],
                "learning_rate": config["learning_rate"], "epochs": config["epochs"]}
    if path.is_file():
        result = read(path)
        if result["protocol"] != protocol:
            raise ValueError("Saved knee-check protocol differs")
    else:
        result = {"status": "running", "protocol": protocol, "runs": []}
        save(path, result)
    complete = {(row["candidate"], row["seed"]) for row in result["runs"]}
    expected = {(row["name"], seed) for row in candidates for seed in seeds}
    if len(complete) != len(result["runs"]) or not complete <= expected:
        raise ValueError("Saved knee-check conditions differ")
    for row in result["runs"]:
        if checkpoint_sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("Saved knee-check checkpoint differs")
    if checkpoint_sha256(config["parent"]) != config["parent_sha256"]:
        raise ValueError("Parent checkpoint changed")
    parent, _ = load_mode_dp_checkpoint(config["parent"], "cpu")
    for candidate in candidates:
        for seed in seeds:
            if (candidate["name"], seed) in complete:
                continue
            run = train_candidate(parent, candidate, seed, config, directory)
            result["runs"].append(run)
            save(path, result)
            print(f"{candidate['name']} seed={seed}: {run['validation_accuracy']:.4%}", flush=True)
    result["status"] = "complete"
    save(path, result)
    return {
        "source": str(path), "seeds": seeds, "trainings": len(result["runs"]),
        "scores": {branch: summarize_seed_scores([r for r in result["runs"] if r["candidate"] == name])
                   for branch, name in source.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-dir", required=True, type=Path)
    parser.add_argument("--check-seeds", nargs="+", type=int, default=[])
    args = parser.parse_args()
    root = args.pair_dir
    protocols = {branch: read(root / branch / "config.json") for branch in ("single", "multi")}
    single, multi = protocols.values()
    ignored = {"output_dir", "evaluation_seeds", "evaluation_seeds_resolved"}
    if {k: v for k, v in single.items() if k not in ignored} != {k: v for k, v in multi.items() if k not in ignored}:
        raise ValueError("Search configuration differs beyond the scoring seeds")
    single_seeds, multi_seeds = single["evaluation_seeds_resolved"], multi["evaluation_seeds_resolved"]
    if not set(single_seeds) < set(multi_seeds) or set(args.check_seeds) & set(multi_seeds):
        raise ValueError("Unexpected overlap of search and check seeds")
    records = {branch: read(root / branch / "evaluations.json") for branch in protocols}
    summaries = {branch: read(root / branch / "summary.json") for branch in protocols}
    trajectories = {branch: audit(root / branch) for branch in protocols}
    rescored = read(root / "single_rescore" / "results.json")
    if any(row["status"] != "complete" for row in [*trajectories.values(), *summaries.values(), rescored]):
        raise ValueError("Both search trajectories and the single-seed front rescoring must be complete")
    if rescored["comparison"]["all_seeds"]["seeds"] != multi_seeds:
        raise ValueError("Final reporting seeds must match")
    count = single["population"]
    for row_a, row_b in zip(records["single"][:2 * count], records["multi"][:2 * count], strict=True):
        if row_a["genome"] != row_b["genome"] or row_a["name"] != row_b["name"]:
            raise ValueError("The initial population or first offspring differs")

    single_final = rescored["comparison"]["all_seeds"]
    single_candidates = rescored["protocol"]["candidates"]
    multi_front = unique_front(summaries["multi"], records["multi"])
    multi_candidates = [
        {**{key: row[key] for key in ("name", "genome", "parameters")}, "flops": row["objectives"][1]}
        for row in multi_front
    ]
    multi_runs = [{**run, "candidate": row["name"]} for row in multi_front for run in row["seed_runs"]]
    multi_final = score_candidates(multi_candidates, multi_runs, multi_seeds)
    multi_knee = next(row for row in summaries["multi"]["population"] if row["name"] == summaries["multi"]["selected_knee"])
    multi_final["knee"] = multi_knee.get("cached_from", multi_knee["name"])
    choices = {branch: next(row for row in candidates if row["name"] == scores["knee"])
               for branch, candidates, scores in [("single", single_candidates, single_final),
                                                   ("multi", multi_candidates, multi_final)]}

    single_by_mask, multi_by_mask = (evaluations_by_mask(records[branch]) for branch in protocols)
    new = [r for r in rescored["runs"] if r["source"] == "new fixed-mask training"]
    masks = {row["name"]: tuple(row["genome"]) for row in single_candidates}
    for row in new:
        if checkpoint_sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("Rescored checkpoint hash differs")
        single_by_mask[masks[row["candidate"]], row["seed"]] = row
    shared = verify_shared_scores(single_by_mask, multi_by_mask)
    seconds = read(root / "process_timing.json")
    result = {
        "status": "checking_knees" if args.check_seeds else "complete",
        "population": count, "generations": single["generations"],
        "first_offspring_masks_match": True, "common_mask_seed_scores_verified": shared,
        "search_seeds_for_comparison": multi_seeds, "trajectories": trajectories,
        "single": {"search_knee": summaries["single"]["selected_knee"], "final": single_final,
                   "cost": run_cost(records["single"], count, new, seconds["single"] + seconds["single_rescore"])},
        "multi": {"search_knee": summaries["multi"]["selected_knee"], "final": multi_final,
                  "cost": run_cost(records["multi"], count, [], seconds["multi"])},
        "knees_same_mask": choices["single"]["genome"] == choices["multi"]["genome"],
    }
    save(root / "comparison.json", result)
    check = independent_knees(root, rescored["protocol"], choices, args.check_seeds)
    if check is not None:
        result["independent_check"] = check
        result["status"] = "complete"
        save(root / "comparison.json", result)
    print(f"Saved: {root / 'comparison.json'}")


if __name__ == "__main__":
    main()
