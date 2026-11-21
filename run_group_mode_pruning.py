"""MODE pilot with grouped residual output and independent hidden channels.

Runs are isolated, save every evaluated candidate, and never load test data.
The initial probability and floor/clip boundary handling are implementation
choices; this remains a pilot rather than a complete paper reproduction.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from algorithms.group_genome import checkpoint_sha256, genome_layout, model_from_genome
from algorithms.evaluation_cache import EvaluationCache
from algorithms.mode_search import choose_knee, nondominated_fronts, offspring, select_parent_offspring
from algorithms.multiseed_scoring import summarize_seed_scores
from algorithms.structured_pruning import repair_genome
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DATA_DIR, DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.atomic_io import atomic_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=None,
                        help="Fixed candidate-training seeds; default uses the search seed once.")
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--keep-probability", type=float, default=0.9)
    parser.add_argument("--f0", type=float, default=0.4)
    parser.add_argument("--cr", type=float, default=0.1)
    parser.add_argument("--binarization", choices=("floor_clip", "stochastic_clip"), default="floor_clip")
    parser.add_argument("--reuse-duplicate-genomes", action="store_true",
                        help="Reuse same-run fixed-seed evaluation and checkpoint for identical genomes.")
    parser.add_argument("--deduplicate-survivors", action="store_true",
                        help="Exploratory selection preferring distinct genomes after pairwise dominance.")
    parser.add_argument("--resume", action="store_true", help="Resume a candidate-boundary search state.")
    parser.add_argument("--max-evaluations-this-run", type=int, help="Pause after this many candidates (for controlled checks).")
    args = parser.parse_args()
    evaluation_seeds = args.evaluation_seeds if args.evaluation_seeds is not None else [args.seed]
    if (args.population < 3 or args.generations < 1 or args.epochs < 1 or args.lr <= 0
            or not 0 < args.keep_probability <= 1 or not 0 < args.f0 <= 1 or not 0 <= args.cr <= 1
            or (args.max_evaluations_this_run is not None and args.max_evaluations_this_run < 1)):
        parser.error("Invalid population, generations, epochs, learning rate or probability")
    if len(set(evaluation_seeds)) != len(evaluation_seeds) or any(s < 0 or s >= 2**32 for s in evaluation_seeds):
        parser.error("Evaluation seeds must be distinct integers in [0, 2**32)")
    parent_path = Path(args.checkpoint)
    data_provenance = dataset_identity(args.data_dir)
    parent, parent_payload = load_mode_dp_checkpoint(parent_path, "cpu")
    require_compatible(parent_payload.get("extra", {}).get("dataset_provenance"), data_provenance, "Parent checkpoint")
    parent_hash = checkpoint_sha256(parent_path)
    group_sizes, hidden_sizes = genome_layout(parent)
    sizes = group_sizes + hidden_sizes
    rng = np.random.default_rng(args.seed)
    rounding_rng = np.random.default_rng(args.seed + 1_000_000)
    out = Path(args.output_dir)
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError(out)
    else:
        out.mkdir(parents=True, exist_ok=False)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=args.resume)
    seed_dir = out / "seed_results"
    seed_dir.mkdir(exist_ok=args.resume)
    stable_args = {k: v for k, v in vars(args).items() if k not in ("resume", "max_evaluations_this_run")}
    config = {**stable_args, "dataset_provenance": data_provenance, "source_sha256": parent_hash, "group_sizes": group_sizes,
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(DEVICE),
                          "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None},
              "hidden_sizes": hidden_sizes, "gene_count": sum(sizes),
              "initialization": "all-ones first individual, remaining independent Bernoulli keep probability; repair empty groups",
              "evaluation_seeds_resolved": evaluation_seeds,
              "training": "each seed starts from same initial checkpoint; seed reset after model construction",
              "scoring": "mean final-epoch validation accuracy across evaluation seeds, plus FLOPs; sample standard deviation reported but not an objective",
              "representative_checkpoint_policy": "seed accuracy closest to mean, ties resolved by lower seed; not an ensemble or mean-scoring checkpoint",
              "scope": "stem, output channel groups, projection shortcuts, conv1 hidden channels and classifier inputs",
              "mutation": "DE/current/1, binomial crossover, selected binarization, repair empty groups",
              "binarization_note": "floor_clip uses the paper floor with assumed clipping; stochastic_clip is an exploratory alternative",
              "mutation_limit": "with binary inputs and 0<F<1 floor/clip does not turn 0 into 1, except repair of an empty segment",
              "selection": "pairwise parent-child dominance, then nondominated sorting and crowding; optional unique-genome preference is an exploratory deviation",
              "cache_note": "optional within-run reuse assumes repeated fixed-seed training is deterministic; duplicate survivor preference is separately controlled",
              "splits": ["train", "val"]}
    if args.resume:
        if json.loads((out / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Search configuration, source, dataset or runtime differs from saved configuration")
    else:
        atomic_write(out / "config.json", lambda p: p.write_text(json.dumps(config, indent=2), encoding="utf-8"))
    records = []
    generations = []
    cache = EvaluationCache()

    def write_json(name, value):
        atomic_write(out / name, lambda p: p.write_text(json.dumps(value, indent=2), encoding="utf-8"))

    def evaluate_genome(genome, generation, index, parent_name=None):
        genome = repair_genome(genome, sizes)
        name = f"g{generation:03d}_i{index:03d}"
        cache_started = time.perf_counter()
        cached = cache.alias(genome, name, parent_name) if args.reuse_duplicate_genomes else None
        if cached is not None:
            cached["original_evaluation_wall_seconds"] = cached["candidate_wall_seconds"]
            cached["candidate_wall_seconds"] = time.perf_counter() - cache_started
            records.append(cached)
            write_json("evaluations.json", records)
            print(f"{name}: reused identical genome from {cached['cached_from']}", flush=True)
            return {**cached, "genome": np.asarray(cached["genome"], dtype=np.uint8)}
        candidate_started = time.perf_counter()
        seed_runs = []
        parameter_count = None
        for evaluation_seed in evaluation_seeds:
            model, genome = model_from_genome(parent, genome)
            model = model.to(DEVICE)
            set_seed(evaluation_seed)
            train_loader, val_loader = get_dataloaders(seed=evaluation_seed, data_dir=args.data_dir)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
            history = []
            for epoch in range(1, args.epochs + 1):
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
                history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc})
            val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
            _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
            parameter_count = sum(p.numel() for p in model.parameters())
            path = checkpoints / (f"{name}.pth" if len(evaluation_seeds) == 1 else f"{name}_seed_{evaluation_seed}.pth")
            payload = {"source_sha256": parent_hash, "dataset_provenance": data_provenance, "genome": genome.tolist(), "seed": evaluation_seed,
                       "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            atomic_write(path, lambda p: torch.save(payload, p))
            seed_runs.append({"seed": evaluation_seed, "validation_accuracy": val_acc, "validation_loss": val_loss,
                              "flops": flops, "checkpoint": str(path), "checkpoint_sha256": checkpoint_sha256(path), "history": history})
            (seed_dir / f"{name}.json").write_text(json.dumps(seed_runs, indent=2), encoding="utf-8")
            print(f"{name} seed={evaluation_seed}: val={val_acc:.4%}", flush=True)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        score = summarize_seed_scores(seed_runs)
        val_acc, val_loss, flops = score["validation_accuracy"], score["validation_loss"], score["flops"]
        record = {"name": name, "parent_name": parent_name, "genome": genome.tolist(),
                  "objectives": [1.0 - val_acc, flops], "validation_accuracy": val_acc,
                  "validation_accuracy_sample_std": score["validation_accuracy_sample_std"],
                  "validation_loss": val_loss, "parameters": parameter_count,
                  "checkpoint": score["checkpoint"], "representative_seed": score["representative_seed"],
                  "representative_validation_accuracy": score["representative_validation_accuracy"],
                  "seed_runs": seed_runs, "history": seed_runs[0]["history"],
                  "candidate_wall_seconds": time.perf_counter() - candidate_started}
        records.append(record)
        if args.reuse_duplicate_genomes:
            cache.remember(genome, record)
        write_json("evaluations.json", records)
        print(f"{name}: val={val_acc:.4%}, GFLOPs={flops/1e9:.4f}, genes={int(genome.sum())}/{len(genome)}", flush=True)
        return {**record, "genome": genome}

    state_path = out / "search_state.json"
    population, children, phase, generation = [], [], "initial", 0

    def save_state(status="running"):
        write_json("search_state.json", {"version": 1, "status": status, "phase": phase,
                   "generation": generation, "population": [p["name"] for p in population],
                   "children": [p["name"] for p in children], "records": records,
                   "generations": generations, "rng": rng.bit_generator.state,
                   "rounding_rng": rounding_rng.bit_generator.state})

    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["version"] != 1:
            raise ValueError("Unsupported search-state version")
        records = state["records"]
        generations = state["generations"]
        phase, generation = state["phase"], state["generation"]
        by_name = {}
        for record in records:
            for run in record["seed_runs"]:
                if checkpoint_sha256(run["checkpoint"]) != run["checkpoint_sha256"]:
                    raise ValueError(f"Candidate checkpoint changed: {run['checkpoint']}")
            if args.reuse_duplicate_genomes and not record.get("cached_from"):
                cache.remember(record["genome"], record)
            by_name[record["name"]] = {**record, "genome": np.asarray(record["genome"], dtype=np.uint8)}
        population = [by_name[name] for name in state["population"]]
        children = [by_name[name] for name in state["children"]]
        rng.bit_generator.state = state["rng"]
        rounding_rng.bit_generator.state = state["rounding_rng"]
    else:
        save_state()

    completed_this_run = 0

    def pause_if_requested():
        if args.max_evaluations_this_run is not None and completed_this_run >= args.max_evaluations_this_run:
            save_state("paused")
            print(f"Paused at candidate boundary after {completed_this_run} evaluations.", flush=True)
            return True
        return False

    if phase == "initial":
        while len(population) < args.population:
            i = len(population)
            mask = np.ones(sum(sizes), dtype=np.uint8) if i == 0 else (rng.random(sum(sizes)) < args.keep_probability).astype(np.uint8)
            population.append(evaluate_genome(repair_genome(mask, sizes), 0, i))
            completed_this_run += 1
            save_state()
            if pause_if_requested():
                return
        phase = "offspring"
        save_state()
    while generation < args.generations:
        while len(children) < args.population:
            i = len(children)
            trial = offspring(population, i, generation, args.generations, args.f0, args.cr, rng, sizes,
                              binarization=args.binarization, rounding_rng=rounding_rng)
            children.append(evaluate_genome(trial, generation + 1, i, parent_name=population[i]["name"]))
            completed_this_run += 1
            save_state()
            if pause_if_requested():
                return
        population = select_parent_offspring(population, children, prefer_unique=args.deduplicate_survivors)
        generations.append({"generation": generation + 1, "selected": [p["name"] for p in population],
                            "children": [p["name"] for p in children]})
        generation += 1
        children = []
        write_json("generations.json", generations)
        save_state()
    front = nondominated_fronts(population)[0]
    selected = population[choose_knee(population)]
    write_json("summary.json", {"status": "complete", "scoring_seeds": evaluation_seeds,
                                "checkpoint_note": config["representative_checkpoint_policy"],
                                "pareto_front": [population[i]["name"] for i in front],
                                "selected_knee": selected["name"], "selected_checkpoint": selected["checkpoint"],
                                "population": [{**p, "genome": p["genome"].tolist()} for p in population],
                                "generations": generations})
    save_state("complete")
    print(f"Complete. Knee: {selected['name']}", flush=True)


if __name__ == "__main__":
    main()
