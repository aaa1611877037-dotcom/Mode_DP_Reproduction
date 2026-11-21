"""Run paired, multiseed MODE binarization pilots and summarize diversity.

Both methods use the same source checkpoint and paired initial search/training
seeds. Once their populations differ, later search trajectories need not have
matching parents. Each stage is isolated and its completed summary may be
reused; an incomplete stage is never overwritten.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def metrics(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    evaluations = json.loads((directory / "evaluations.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete":
        raise ValueError(f"Incomplete run: {directory}")
    by_name = {record["name"]: record for record in evaluations}
    population = summary["population"]
    knee = by_name[summary["selected_knee"]]
    children = [row for row in evaluations if row["parent_name"] is not None]
    up = down = duplicate = 0
    for child in children:
        parent = by_name[child["parent_name"]]
        pairs = list(zip(parent["genome"], child["genome"]))
        up += sum(a == 0 and b == 1 for a, b in pairs)
        down += sum(a == 1 and b == 0 for a, b in pairs)
        duplicate += int(parent["genome"] == child["genome"])
    genomes = [tuple(item["genome"]) for item in population]
    distances = [sum(a != b for a, b in zip(genomes[i], genomes[j])) / len(genomes[i])
                 for i in range(len(genomes)) for j in range(i + 1, len(genomes))]
    return {
        "evaluations": len(evaluations), "children": len(children),
        "knee_name": knee["name"], "knee_accuracy": knee["validation_accuracy"],
        "knee_flops": knee["objectives"][1], "knee_checkpoint": knee["checkpoint"],
        "front_names": summary["pareto_front"],
        "best_population_accuracy": max(item["validation_accuracy"] for item in population),
        "minimum_population_flops": min(item["objectives"][1] for item in population),
        "final_unique_genomes": len(set(genomes)),
        "final_mean_pairwise_hamming_fraction": statistics.mean(distances) if distances else 0.0,
        "children_identical_to_parent": duplicate, "bits_0_to_1": up, "bits_1_to_0": down,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--keep-probability", type=float, default=0.9)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds or args.population < 3 or args.generations < 1 or args.epochs < 1:
        parser.error("Seeds must be unique; population >= 3, generations and epochs >= 1")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    config = {**vars(args), "methods": ["floor_clip", "stochastic_clip"],
              "paired_design": "same source, seed and initial population per pair; search populations may diverge",
              "scope": "pilot, not paper 30x40 or three-epoch 0.01 protocol",
              "data": "training and validation only", "f0": 0.4, "cr": 0.1}
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("Existing output directory has different comparison settings")
    else:
        write_json(config_path, config)
    report = {"status": "running", "config": config, "runs": []}
    write_json(root / "progress.json", report)

    try:
        for seed in args.seeds:
            for method in config["methods"]:
                stage = root / f"seed_{seed}" / method
                stage.parent.mkdir(parents=True, exist_ok=True)
                if (stage / "summary.json").exists():
                    print(f"[reuse] seed={seed} method={method}", flush=True)
                else:
                    if stage.exists():
                        raise RuntimeError(f"Incomplete stage exists; preserve and inspect before restarting: {stage}")
                    command = [sys.executable, "-u", str(ROOT / "run_group_mode_pruning.py"),
                               "--output-dir", str(stage), "--seed", str(seed),
                               "--population", str(args.population), "--generations", str(args.generations),
                               "--epochs", str(args.epochs), "--lr", str(args.lr),
                               "--keep-probability", str(args.keep_probability), "--binarization", method]
                    print(f"[start] seed={seed} method={method}", flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                item = {"seed": seed, "method": method, **metrics(stage)}
                report["runs"].append(item)
                write_json(root / "progress.json", report)
                print(f"[done] seed={seed} method={method} knee={item['knee_accuracy']:.4%} "
                      f"GFLOPs={item['knee_flops']/1e9:.4f}", flush=True)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        write_json(root / "progress.json", report)
        raise

    fields = ["knee_accuracy", "knee_flops", "best_population_accuracy", "minimum_population_flops",
              "final_unique_genomes", "final_mean_pairwise_hamming_fraction", "children_identical_to_parent",
              "bits_0_to_1", "bits_1_to_0"]
    report["aggregate"] = {}
    for method in config["methods"]:
        subset = [item for item in report["runs"] if item["method"] == method]
        report["aggregate"][method] = {
            field: {"mean": statistics.mean(item[field] for item in subset),
                    "sample_std": statistics.stdev(item[field] for item in subset) if len(subset) > 1 else None}
            for field in fields
        }
    report["status"] = "complete"
    write_json(root / "progress.json", report)
    write_json(root / "summary.json", report)
    print(f"All paired runs complete: {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
