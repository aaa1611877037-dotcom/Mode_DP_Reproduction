"""Compare paired fixed-architecture fine-tuning results across learning rates."""
import argparse
import json
from pathlib import Path
import statistics


def describe(values):
    return {"mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="experiments/paper_mode_dp/seed_42/group_training_stability_20261120/results.json")
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    paths = [Path(args.baseline), Path(args.comparison)]
    datasets = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(d["status"] != "complete" for d in datasets):
        raise ValueError("Both experiments must be complete")
    configs = [d["config"] for d in datasets]
    if configs[0].get("dataset_provenance") != configs[1].get("dataset_provenance"):
        raise ValueError("Experiments are not paired: dataset_provenance")
    for key in ("parent_sha256", "training_seeds", "epochs", "optimizer", "batchnorm", "data", "rng"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Experiments are not paired: {key}")
    genome_maps = [{m["name"]: m["genome"] for m in d["models"]} for d in datasets]
    if genome_maps[0] != genome_maps[1]:
        raise ValueError("Architecture masks differ across experiments")
    names = list(genome_maps[0])
    seeds = configs[0]["training_seeds"]
    reports = []
    paired = []
    for model in names:
        model_runs = []
        for dataset in datasets:
            rows = [r for r in dataset["runs"] if r["model"] == model]
            if len(rows) != len(seeds) or {r["training_seed"] for r in rows} != set(seeds):
                raise ValueError(f"Missing or duplicate seed for {model}")
            rows = sorted(rows, key=lambda r: r["training_seed"])
            if any(len(row["epochs"]) != configs[0]["epochs"] for row in rows):
                raise ValueError("Unexpected number of epochs")
            if any(row["flops"] != rows[0]["flops"] for row in rows):
                raise ValueError("Inconsistent FLOPs within model")
            final = [row["epochs"][-1]["validation_accuracy"] for row in rows]
            mean_across_epochs = [statistics.mean(e["validation_accuracy"] for e in row["epochs"]) for row in rows]
            ranges = [max(e["validation_accuracy"] for e in row["epochs"]) -
                      min(e["validation_accuracy"] for e in row["epochs"]) for row in rows]
            reports.append({"model": model, "learning_rate": dataset["config"]["learning_rate"],
                            "flops": rows[0]["flops"], "final_accuracy": describe(final),
                            "mean_of_epoch_accuracies": describe(mean_across_epochs),
                            "within_run_epoch_range": describe(ranges),
                            "seed_results": [{"seed": r["training_seed"], "before": r["validation_before"]["accuracy"],
                                              "epochs": [e["validation_accuracy"] for e in r["epochs"]]} for r in rows]})
            model_runs.append(rows)
        differences = [b["epochs"][-1]["validation_accuracy"] - a["epochs"][-1]["validation_accuracy"]
                       for a, b in zip(*model_runs)]
        if any(x["flops"] != y["flops"] or x["validation_before"] != y["validation_before"]
               for x, y in zip(*model_runs)):
            raise ValueError("Initial validation metrics or FLOPs differ between paired runs")
        paired.append({"model": model, "final_accuracy_comparison_minus_baseline": describe(differences),
                       "differences_by_seed": dict(zip(map(str, sorted(seeds)), differences))})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "complete", "inputs": [str(p) for p in paths],
              "limits": "Three fixed architectures, three training seeds, one parent and one validation split. Epoch averages are diagnostic, not validated as unbiased estimators.",
              "training_seeds": seeds, "epochs": configs[0]["epochs"], "results": reports, "paired": paired}
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for row in reports:
        final, ranges = row["final_accuracy"], row["within_run_epoch_range"]
        sd = f"{final['sample_std']:.4%}" if final["sample_std"] is not None else "n/a"
        print(f"{row['model']} lr={row['learning_rate']}: final={final['mean']:.4%} "
              f"sample_sd={sd} mean_epoch_range={ranges['mean']:.4%}")
    print(f"Saved: {output / 'results.json'}")


if __name__ == "__main__":
    main()
