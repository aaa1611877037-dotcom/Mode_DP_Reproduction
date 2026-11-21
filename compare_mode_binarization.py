"""Compare DE binary mappings using paired, synthetic initial populations.

This is an operator-only diagnostic: no model is trained, no fitness is used,
and each generation setting starts from the same initial populations. The
paper specifies floor but leaves binary boundary handling unspecified. Round
and stochastic rounding are explicitly exploratory alternatives, not paper
implementations.
"""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from algorithms.group_genome import genome_layout
from algorithms.structured_pruning import repair_genome
from models.paper_mode_dp import load_mode_dp_checkpoint


def one_trial(population, sizes, generation, generations, f0, cr, seed):
    rng = np.random.default_rng(seed)
    n, width = population.shape
    candidates = {"floor_clip": [], "nearest_clip": [], "stochastic_clip": []}
    out_of_bounds = 0
    crossed = 0
    for i in range(n):
        choices = np.delete(np.arange(n), i)
        r1, r2 = rng.choice(choices, size=2, replace=False)
        parent = population[i].astype(float)
        mutant = parent + f0 * (1 - generation / generations) * (
            population[r1].astype(float) - population[r2].astype(float)
        )
        cross = rng.random(width) <= cr
        cross[rng.integers(width)] = True
        raw = np.where(cross, mutant, parent)
        uniform = rng.random(width)
        crossed += int(cross.sum())
        out_of_bounds += int(((raw < 0) | (raw > 1)).sum())
        prob = np.clip(raw, 0, 1)
        mappings = {
            "floor_clip": np.clip(np.floor(raw), 0, 1).astype(np.uint8),
            "nearest_clip": np.clip(np.rint(raw), 0, 1).astype(np.uint8),
            "stochastic_clip": (uniform < prob).astype(np.uint8),
        }
        for name, mask in mappings.items():
            candidates[name].append(repair_genome(mask, sizes))
    results = {}
    for name, children in candidates.items():
        children = np.stack(children)
        before_zero = population == 0
        before_one = population == 1
        pairwise = [np.mean(children[i] != children[j]) for i in range(n) for j in range(i + 1, n)]
        results[name] = {
            "bits_0_to_1": int(np.sum(before_zero & (children == 1))),
            "bits_1_to_0": int(np.sum(before_one & (children == 0))),
            "identical_to_parent": int(np.all(children == population, axis=1).sum()),
            "unique_children": len({row.tobytes() for row in children}),
            "kept_fraction": float(children.mean()),
            "mean_pairwise_hamming_fraction": float(np.mean(pairwise)),
        }
    return {"crossed_bits": crossed, "raw_out_of_bounds_bits": out_of_bounds, "methods": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--f0", type=float, default=0.4)
    parser.add_argument("--cr", type=float, default=0.1)
    args = parser.parse_args()
    if args.population < 3 or args.generations < 2 or not 0 < args.f0 < 1 or not 0 <= args.cr <= 1:
        parser.error("invalid population, generations, f0 or cr")
    parent, _ = load_mode_dp_checkpoint(args.checkpoint, "cpu")
    groups, hidden = genome_layout(parent)
    sizes = groups + hidden
    width = sum(sizes)
    generation_indices = sorted({0, args.generations // 2, args.generations - 1})
    results = []
    for keep in (0.5, 0.9):
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            initial = np.stack([repair_genome((rng.random(width) < keep).astype(np.uint8), sizes)
                                for _ in range(args.population)])
            initial[0] = 1
            for generation in generation_indices:
                result = one_trial(initial, sizes, generation, args.generations, args.f0, args.cr, seed + 10000)
                results.append({"keep_probability": keep, "population_seed": seed, "generation": generation,
                                "mutation_factor": args.f0 * (1 - generation / args.generations), **result})
    summary = []
    fields = ["bits_0_to_1", "bits_1_to_0", "identical_to_parent", "unique_children", "kept_fraction", "mean_pairwise_hamming_fraction"]
    for keep in (0.5, 0.9):
        for generation in generation_indices:
            for method in ("floor_clip", "nearest_clip", "stochastic_clip"):
                subset = [r["methods"][method] for r in results if r["keep_probability"] == keep and r["generation"] == generation]
                summary.append({"keep_probability": keep, "generation": generation, "method": method,
                                "means": {f: statistics.mean(r[f] for r in subset) for f in fields}})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    artifact = {"config": {"population": args.population, "generations": args.generations,
                           "seeds": args.seeds, "f0": args.f0, "cr": args.cr, "gene_count": width,
                           "group_sizes": sizes, "initialization": "Bernoulli masks plus one all-ones individual",
                           "design": "same initial masks and random donor/crossover draws for each mapping; each generation independently sampled, no fitness or selection",
                           "boundaries": "floor_clip follows specified floor with assumed clip; nearest and stochastic are exploratory alternatives"},
                "trials": results, "summary": summary}
    (output / "results.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    for item in summary:
        means = item["means"]
        print(f"keep={item['keep_probability']:.1f} g={item['generation']:02d} {item['method']}: "
              f"0->1={means['bits_0_to_1']:.1f}, 1->0={means['bits_1_to_0']:.1f}, "
              f"same_parent={means['identical_to_parent']:.1f}/{args.population}")
    print(f"Saved: {output / 'results.json'}")


if __name__ == "__main__":
    main()
