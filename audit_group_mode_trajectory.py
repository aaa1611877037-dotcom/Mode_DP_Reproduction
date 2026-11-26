"""Replay a floor/clip search and report per-generation diversity and Pareto objectives."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from algorithms.group_genome import checkpoint_sha256
from algorithms.mode_search import choose_knee, nondominated_fronts, select_parent_offspring
from utils.atomic_io import atomic_write


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def repair(mask, sizes):
    start = 0
    repaired = 0
    for size in sizes:
        stop = start + size
        if not mask[start:stop].any():
            mask[start] = 1
            repaired += 1
        start = stop
    return mask, repaired


def replay_offspring(population, index, generation, config, rng, sizes):
    """Recreate donor/crossover draws and count values outside the bit domain."""
    parents = np.array([row["genome"] for row in population], dtype=np.int8)
    first, second = rng.choice([i for i in range(len(parents)) if i != index], 2, replace=False)
    target = parents[index]
    factor = config["f0"] * (1 - generation / config["generations"])
    crossed = rng.random(len(target)) <= config["cr"]
    crossed[rng.integers(len(target))] = True
    raw = target + crossed * factor * (parents[first] - parents[second])
    genome, repaired = repair(np.clip(np.floor(raw), 0, 1).astype(np.uint8), sizes)
    return genome.tolist(), {
        "raw_below_zero": int(np.count_nonzero(raw < 0)),
        "raw_above_one": int(np.count_nonzero(raw > 1)),
        "empty_groups_repaired": repaired,
        "flips_0_to_1": int(np.count_nonzero(genome > target)),
        "flips_1_to_0": int(np.count_nonzero(genome < target)),
        "identical_to_parent": int(np.array_equal(target, genome)),
    }


def describe(population):
    bits = [tuple(row["genome"]) for row in population]
    distances = [sum(x != y for x, y in zip(a, b, strict=True)) / len(a) for a, b in combinations(bits, 2)]
    front = [population[i] for i in nondominated_fronts(population)[0]]
    knee = population[choose_knee(population)]
    return {
        "unique_masks": len(set(bits)),
        "mean_pairwise_hamming_fraction": mean(distances) if distances else 0.0,
        "keep_fraction": mean(sum(mask) / len(mask) for mask in bits),
        "best_validation_accuracy": max(row["validation_accuracy"] for row in population),
        "minimum_flops": min(row["objectives"][1] for row in population),
        "pareto_front": [
            {"name": row["name"], "accuracy": row["validation_accuracy"], "flops": row["objectives"][1]}
            for row in front
        ],
        "pareto_unique_masks": len({tuple(row["genome"]) for row in front}),
        "knee": {"name": knee["name"], "accuracy": knee["validation_accuracy"], "flops": knee["objectives"][1]},
    }


def audit(run_dir):
    config = read(run_dir / "config.json")
    state = read(run_dir / "search_state.json")
    if config["binarization"] != "floor_clip":
        raise ValueError("This audit replays floor/clip binarization")
    rng = np.random.default_rng(config["seed"])
    sizes = config["group_sizes"] + config["hidden_sizes"]
    width, count = sum(sizes), config["population"]
    records = state["records"]
    if state["generation"] != len(state["generations"]):
        raise ValueError("Saved generation counter differs from the selection history")
    first_seen = {}
    checked_checkpoints = {}

    def check_record(row, genome, name, parent=None):
        if row["name"] != name or row["parent_name"] != parent or row["genome"] != genome:
            raise ValueError(f"Genome, name or parent differs from replay at {name}")
        previous = first_seen.setdefault(tuple(genome), row)
        if config["reuse_duplicate_genomes"] and previous is not row:
            keys = ("objectives", "history", "checkpoint", "validation_accuracy", "validation_loss", "seed_runs")
            if row.get("cached_from") != previous["name"] or any(row[key] != previous[key] for key in keys):
                raise ValueError(f"Cached candidate differs from its source at {name}")
        elif "cached_from" in row:
            raise ValueError(f"Unexpected cache entry at {name}")
        for run in row["seed_runs"]:
            path = run["checkpoint"]
            if path not in checked_checkpoints:
                checked_checkpoints[path] = checkpoint_sha256(path)
            if run["checkpoint_sha256"] != checked_checkpoints[path]:
                raise ValueError(f"Checkpoint hash differs at {path}")

    population = records[:count]
    for i, row in enumerate(population):
        mask = np.ones(width, dtype=np.uint8) if i == 0 else (rng.random(width) < config["keep_probability"])
        choices, _ = repair(mask.astype(np.uint8), sizes)
        check_record(row, choices.tolist(), f"g000_i{i:03d}")
    stages = []
    if len(population) == count:
        stages.append({
            "generation": 0, "evaluated_slots": count,
            "fresh_evaluations": sum("cached_from" not in row for row in population),
            **describe(population),
        })
    pending_names = []
    for generation in range(config["generations"]):
        start = (generation + 1) * count
        children = records[start:start + count]
        if not children:
            break
        totals = Counter()
        for i, row in enumerate(children):
            mask, changes = replay_offspring(population, i, generation, config, rng, sizes)
            check_record(row, mask, f"g{generation + 1:03d}_i{i:03d}", population[i]["name"])
            totals.update(changes)
        if generation >= len(state["generations"]):
            pending_names = [row["name"] for row in children]
            break
        if len(children) != count:
            raise ValueError("Completed generation has an incomplete offspring population")
        population = select_parent_offspring(population, children, prefer_unique=config["deduplicate_survivors"])
        recorded = state["generations"][generation]
        if recorded["selected"] != [row["name"] for row in population] or recorded["children"] != [row["name"] for row in children]:
            raise ValueError(f"Survivor selection or offspring list differs at generation {generation + 1}")
        stages.append({
            "generation": generation + 1,
            "evaluated_slots": count, "fresh_evaluations": sum("cached_from" not in row for row in children),
            **totals, **describe(population),
        })
    if rng.bit_generator.state != state["rng"]:
        raise ValueError("Search RNG state differs from replay")
    if state["population"] != [row["name"] for row in population] or state["children"] != pending_names:
        raise ValueError("Saved population or pending offspring differ from replay")
    if state["status"] == "complete":
        summary = read(run_dir / "summary.json")
        final = stages[-1]
        if (len(records) != count * (1 + config["generations"])
                or len(stages) != 1 + config["generations"]
                or summary["selected_knee"] != final["knee"]["name"]
                or summary["pareto_front"] != [row["name"] for row in final["pareto_front"]]):
            raise ValueError("Final candidate count, generation count, front or knee differs")

    pause_path = run_dir / "paused_search_state.json"
    if pause_path.is_file():
        paused = read(pause_path)
        if paused["status"] != "paused" or paused["records"] != records[:len(paused["records"])]:
            raise ValueError("Completed records differ from the paused run")

    fresh = [row for row in records if "cached_from" not in row]
    result = {
        "status": state["status"], "phase": state["phase"],
        "evaluated_slots": len(records), "unique_masks": len(first_seen),
        "fresh_evaluations": len(fresh), "cached_slots": len(records) - len(fresh),
        "checkpoint_files_verified": len(checked_checkpoints),
        "checkpoint_bytes": sum(Path(path).stat().st_size for path in checked_checkpoints),
        "mean_fresh_candidate_seconds": mean(row["candidate_wall_seconds"] for row in fresh) if fresh else None,
        "pause_prefix_verified": pause_path.is_file(),
        "generations": stages,
    }
    timing = run_dir / "process_timing.json"
    if timing.is_file():
        result["process_timing"] = read(timing)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir)
    if args.output:
        atomic_write(args.output, lambda path: path.write_text(json.dumps(result, indent=2), encoding="utf-8"))
    print(f"{result['status']}: {result['evaluated_slots']} slots, "
          f"{result['fresh_evaluations']} fresh, {result['cached_slots']} cached")
    for row in result["generations"]:
        knee = row["knee"]
        print(f"g{row['generation']}: {row['unique_masks']} unique masks, "
              f"Hamming={row['mean_pairwise_hamming_fraction']:.2%}, "
              f"{row['pareto_unique_masks']} unique Pareto masks, "
              f"knee={knee['name']} {knee['accuracy']:.2%} / {knee['flops'] / 1e9:.4f} GFLOPs")


if __name__ == "__main__":
    main()
