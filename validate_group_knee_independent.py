"""Re-evaluate a fixed search knee with disjoint fine-tuning seeds.

This checks training-seed sensitivity on the existing validation split; it is
not an independent data split or an independent architecture search.
"""
import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn as nn

from algorithms.group_genome import checkpoint_sha256, model_from_genome
from algorithms.multiseed_scoring import summarize_seed_scores
from models.paper_mode_dp import load_mode_dp_checkpoint
from profile_dynamic_model import profile_flops
from utils.train_utils import DATA_DIR, DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch
from utils.dataset_provenance import dataset_identity, require_compatible
from utils.atomic_io import atomic_write
from retrain_group_knee import get_rng_state, restore_rng_state


def evaluate_without_advancing_rng(model, loader, criterion, train_loader):
    """Observe validation while preserving the search training RNG stream."""
    state = get_rng_state(train_loader)
    try:
        return evaluate(model, loader, criterion, DEVICE)
    finally:
        restore_rng_state(state, train_loader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[72, 82, 92])
    args = parser.parse_args()
    search = Path(args.search_dir)
    config = json.loads((search / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((search / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete":
        raise ValueError("Source search must be complete")
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(s < 0 or s >= 2**32 for s in args.seeds)
            or set(args.seeds) & set(config["evaluation_seeds_resolved"])):
        raise ValueError("Verification seeds must be unique, valid and disjoint from search evaluation seeds")
    rows = json.loads((search / "evaluations.json").read_text(encoding="utf-8"))
    selected = next(r for r in rows if r["name"] == summary["selected_knee"])
    parent_path = Path(config["checkpoint"])
    if checkpoint_sha256(parent_path) != config["source_sha256"]:
        raise ValueError("Search parent checkpoint hash differs")
    data_dir = config.get("data_dir", str(DATA_DIR))
    provenance = dataset_identity(data_dir)
    require_compatible(config.get("dataset_provenance"), provenance, "Search configuration")
    parent, parent_payload = load_mode_dp_checkpoint(parent_path, "cpu")
    require_compatible(parent_payload.get("extra", {}).get("dataset_provenance"), provenance, "Parent checkpoint")
    selected_payload = torch.load(summary["selected_checkpoint"], map_location="cpu", weights_only=True)
    require_compatible(selected_payload.get("dataset_provenance"), provenance, "Selected checkpoint")
    if selected_payload["source_sha256"] != config["source_sha256"] or selected_payload["genome"] != selected["genome"]:
        raise ValueError("Selected checkpoint does not match search genome and parent")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    result = {"status": "running", "config": {
        "search_dir": str(search), "source_sha256": config["source_sha256"],
        "selected_name": selected["name"], "genome": selected["genome"],
        "search_evaluation_seeds": config["evaluation_seeds_resolved"],
        "verification_seeds": args.seeds, "epochs": config["epochs"], "learning_rate": config["lr"],
        "dataset_provenance": provenance,
        "score": "mean fixed final-epoch validation accuracy", "data": "same training and validation split as search; no test",
        "initial_weights": "same original deepened parent for every seed",
        "intermediate_validation": "measured after each epoch; training RNG states restored to preserve final-only search protocol",
    }, "search_score": {"validation_accuracy": selected["validation_accuracy"],
                         "validation_accuracy_sample_std": selected["validation_accuracy_sample_std"],
                         "flops": selected["objectives"][1]}, "runs": []}

    def save():
        atomic_write(output / "results.json", lambda p: p.write_text(json.dumps(result, indent=2), encoding="utf-8"))

    save()
    for seed in args.seeds:
        started = time.perf_counter()
        model, genome = model_from_genome(parent, selected["genome"])
        model.to(DEVICE)
        set_seed(seed)
        train_loader, val_loader = get_dataloaders(seed=seed, data_dir=data_dir)
        optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"])
        criterion = nn.CrossEntropyLoss()
        history = []
        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_loss, val_acc = evaluate_without_advancing_rng(model, val_loader, criterion, train_loader)
            history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc})
            history[-1].update({"validation_loss": val_loss, "validation_accuracy": val_acc})
            print(f"seed={seed} epoch={epoch}: validation={val_acc:.4%}", flush=True)
        loss, acc = evaluate(model, val_loader, criterion, DEVICE)
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        if flops != selected["objectives"][1]:
            raise ValueError("Verification architecture FLOPs do not match selected search candidate")
        checkpoint = checkpoints / f"seed_{seed}.pth"
        torch.save({"source_sha256": config["source_sha256"], "dataset_provenance": provenance, "genome": genome.tolist(), "seed": seed,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, checkpoint)
        result["runs"].append({"seed": seed, "validation_accuracy": acc, "validation_loss": loss,
                               "flops": flops, "checkpoint": str(checkpoint), "history": history,
                               "wall_seconds": time.perf_counter() - started})
        save()
        print(f"seed={seed}: validation={acc:.4%}, GFLOPs={flops/1e9:.4f}", flush=True)
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["verification_score"] = summarize_seed_scores(result["runs"])
    result["status"] = "complete"
    save()
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
