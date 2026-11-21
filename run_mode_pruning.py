"""Pilot MODE search over physically pruned residual intermediate channels.

This restricted search is an engineering pilot, not the full paper result.
Each individual inherits the same unpruned parent, is fine-tuned, then scored
on validation error and physical Conv/Linear FLOPs. Test data is never loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from algorithms.mode_search import choose_knee, nondominated_fronts, offspring, select
from algorithms.structured_pruning import gene_sizes, prune_model, repair_genome
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import count_parameters, profile_flops
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--f0", type=float, default=0.4)
    parser.add_argument("--cr", type=float, default=0.1)
    args = parser.parse_args()
    if args.population < 3 or args.generations < 1 or args.epochs < 1 or not 0 <= args.cr <= 1 or not 0 < args.f0 <= 1 or args.lr <= 0:
        parser.error("Population must be >=3, generations/epochs >=1, lr>0, 0<f0<=1 and 0<=cr<=1")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir()
    source = Path(args.checkpoint)
    parent, _ = load_mode_dp_checkpoint(source, "cpu")
    sizes = gene_sizes(parent)
    rng = np.random.default_rng(args.seed)
    records = []
    config = vars(args).copy()
    config.update({
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "gene_sizes": sizes,
        "scope": "conv1 intermediate channels only; shortcut and output channels unchanged",
        "initialization": "one unpruned individual, others independent Bernoulli(0.5), repair empty layers",
        "training": "each individual starts from the same unpruned checkpoint with common training seed",
        "mutation_boundary": "floor then clip [0,1], repair empty layers; boundary handling is an implementation assumption",
    })
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def assess(genome, generation, index):
        genome = repair_genome(genome, sizes)
        set_seed(args.seed)
        train_loader, val_loader = get_dataloaders(seed=args.seed)
        model = prune_model(parent, genome).to(DEVICE)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        history = []
        for epoch in range(args.epochs):
            loss, accuracy = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            history.append({"train_loss": loss, "train_accuracy": accuracy})
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        name = f"g{generation:03d}_i{index:03d}"
        path = checkpoint_dir / (name + ".pth")
        torch.save({"genome": genome.tolist(), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path)
        record = {"name": name, "genome": genome.tolist(), "objectives": [1-val_acc, flops],
                  "validation_accuracy": val_acc, "validation_loss": val_loss,
                  "parameters": count_parameters(model)["total"], "checkpoint": str(path), "history": history}
        records.append(record)
        (out / "evaluations.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{name}: val={val_acc:.4%}, GFLOPs={flops/1e9:.4f}, kept={genome.sum()}/{len(genome)}", flush=True)
        del model
        return {**record, "genome": genome}

    population = []
    for index in range(args.population):
        genome = np.ones(sum(sizes), dtype=np.uint8) if index == 0 else rng.integers(0, 2, sum(sizes), dtype=np.uint8)
        population.append(assess(genome, 0, index))
    for generation in range(args.generations):
        children = [assess(offspring(population, i, generation, args.generations, args.f0, args.cr, rng, sizes), generation + 1, i) for i in range(args.population)]
        population = select(population + children, args.population)
    knee = choose_knee(population)
    front = nondominated_fronts(population)[0]
    result = {"status": "complete", "pareto_front": [population[i]["name"] for i in front],
              "selected_knee": population[knee]["name"], "selected_checkpoint": population[knee]["checkpoint"],
              "population": [{**p, "genome": p["genome"].tolist()} for p in population]}
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Complete. Knee: {result['selected_knee']}", flush=True)


if __name__ == "__main__":
    main()
