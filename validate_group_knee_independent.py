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
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch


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
    parent, _ = load_mode_dp_checkpoint(parent_path, "cpu")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    result = {"status": "running", "config": {
        "search_dir": str(search), "source_sha256": config["source_sha256"],
        "selected_name": selected["name"], "genome": selected["genome"],
        "search_evaluation_seeds": config["evaluation_seeds_resolved"],
        "verification_seeds": args.seeds, "epochs": config["epochs"], "learning_rate": config["lr"],
        "score": "mean fixed final-epoch validation accuracy", "data": "same training and validation split as search; no test",
        "initial_weights": "same original deepened parent for every seed",
    }, "search_score": {"validation_accuracy": selected["validation_accuracy"],
                         "validation_accuracy_sample_std": selected["validation_accuracy_sample_std"],
                         "flops": selected["objectives"][1]}, "runs": []}

    def save():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    for seed in args.seeds:
        started = time.perf_counter()
        model, genome = model_from_genome(parent, selected["genome"])
        model.to(DEVICE)
        set_seed(seed)
        train_loader, val_loader = get_dataloaders(seed=seed)
        optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"])
        criterion = nn.CrossEntropyLoss()
        history = []
        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc})
        loss, acc = evaluate(model, val_loader, criterion, DEVICE)
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        if flops != selected["objectives"][1]:
            raise ValueError("Verification architecture FLOPs do not match selected search candidate")
        checkpoint = checkpoints / f"seed_{seed}.pth"
        torch.save({"source_sha256": config["source_sha256"], "genome": genome.tolist(), "seed": seed,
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
