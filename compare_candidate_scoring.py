"""Compare paired multi-seed candidate scores, Pareto status and wall cost."""
import argparse
import json
from pathlib import Path
import statistics


def paired_comparison(left, right):
    """Build a validation-only comparison with strict architecture pairing."""
    if left["status"] != "complete" or right["status"] != "complete":
        raise ValueError("Both experiments must be complete")
    configs = [left["config"], right["config"]]
    for key in ("parent_sha256", "training_seeds", "epochs", "optimizer", "batchnorm", "data", "rng", "timing"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Unpaired configuration: {key}")
    maps = [{r["name"]: r["genome"] for r in d["models"]} for d in (left, right)]
    if maps[0] != maps[1]:
        raise ValueError("Candidate genomes differ between branches")
    seeds = configs[0]["training_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct and nonempty")
    reports = []
    for data in (left, right):
        candidates = []
        for name in maps[0]:
            runs = [r for r in data["runs"] if r["model"] == name]
            if len(runs) != len(seeds) or {r["training_seed"] for r in runs} != set(seeds):
                raise ValueError(f"Invalid paired seed set for {name}")
            if len({r["flops"] for r in runs}) != 1:
                raise ValueError(f"Inconsistent FLOPs for {name}")
            if any(len(r["epochs"]) != data["config"]["epochs"] for r in runs):
                raise ValueError("Incomplete training history")
            accuracy = [r["epochs"][-1]["validation_accuracy"] for r in runs]
            losses = [r["epochs"][-1]["validation_loss"] for r in runs]
            costs = [r["candidate_wall_seconds"] for r in runs]
            candidates.append({"model": name, "flops": runs[0]["flops"],
                               "validation_accuracy_mean": statistics.mean(accuracy),
                               "validation_accuracy_sample_std": statistics.stdev(accuracy) if len(accuracy) > 1 else None,
                               "validation_loss_mean": statistics.mean(losses),
                               "accuracy_by_seed": {str(r["training_seed"]): r["epochs"][-1]["validation_accuracy"] for r in runs},
                               "candidate_wall_seconds_by_seed": {str(r["training_seed"]): r["candidate_wall_seconds"] for r in runs},
                               "single_seed_wall_seconds_mean": statistics.mean(costs),
                               "all_seeds_wall_seconds": sum(costs)})
        candidates.sort(key=lambda x: (-x["validation_accuracy_mean"], x["model"]))
        for rank, item in enumerate(candidates, 1):
            item["accuracy_rank"] = rank
            item["pareto_nondominated"] = not any(
                (other["validation_accuracy_mean"] >= item["validation_accuracy_mean"] and other["flops"] <= item["flops"])
                and (other["validation_accuracy_mean"] > item["validation_accuracy_mean"] or other["flops"] < item["flops"])
                for other in candidates if other is not item
            )
        reports.append({"learning_rate": data["config"]["learning_rate"], "candidates": candidates})
    return {"status": "complete", "seed_count": len(seeds), "training_seeds": seeds,
            "epoch": configs[0]["epochs"], "branches": reports,
            "limits": "Accuracy rank uses fixed final epoch and is not a model selection recommendation. Candidates were selected on the same validation set, share one parent and split, and three seeds do not establish generalization. Timing includes diagnostic overhead and depends on machine load.",
            "timing_definition": configs[0]["timing"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exploratory", required=True)
    parser.add_argument("--paper-rate", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    inputs = [Path(args.exploratory), Path(args.paper_rate)]
    left, right = [json.loads(path.read_text(encoding="utf-8")) for path in inputs]
    result = paired_comparison(left, right)
    result["inputs"] = [str(path) for path in inputs]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for branch in result["branches"]:
        print(f"learning_rate={branch['learning_rate']}")
        for item in branch["candidates"]:
            sd = item["validation_accuracy_sample_std"]
            sd_text = f"{sd:.4%}" if sd is not None else "n/a"
            print(f"  rank={item['accuracy_rank']} {item['model']} acc={item['validation_accuracy_mean']:.4%} "
                  f"sd={sd_text} gflops={item['flops']/1e9:.4f} "
                  f"wall3={item['all_seeds_wall_seconds']:.1f}s pareto={item['pareto_nondominated']}")
    print(f"Saved: {output / 'results.json'}")


if __name__ == "__main__":
    main()
