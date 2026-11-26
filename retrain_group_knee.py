"""Resume-safe retraining of a fixed grouped-pruning knee or all-channel control.

Uses the representative trained checkpoint from an explicitly selected search
result, rather than claiming that a multi-seed mean is itself a model. Never
loads the test split. Best validation accuracy (then loss) includes epoch 0.
Full local optimizer and random state are saved at every completed epoch.
"""
import argparse
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.nn as nn

from algorithms.group_genome import checkpoint_sha256, load_group_checkpoint
from utils.train_utils import DATA_DIR, DEVICE, evaluate, get_dataloaders, set_seed, train_one_epoch
from utils.dataset_provenance import dataset_identity, require_compatible


def atomic_write(path, writer):
    """Write a new file first, then atomically replace the previous version."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def cpu_state(model):
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def get_rng_state(train_loader):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "train_loader_generator": train_loader.generator.get_state()}


def restore_rng_state(state, train_loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Cannot faithfully resume CUDA RNG state without CUDA")
        torch.cuda.set_rng_state_all(state["cuda"])
    train_loader.generator.set_state(state["train_loader_generator"])


def unpruned_search_source(search, scoring_seed):
    """Find the original all-channel candidate with the matched warm-up seed."""
    evaluations = json.loads((Path(search) / "evaluations.json").read_text(encoding="utf-8"))
    candidates = [row for row in evaluations if row["parent_name"] is None
                  and row["genome"] and all(gene == 1 for gene in row["genome"])]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one original all-channel candidate")
    candidate = candidates[0]
    runs = [row for row in candidate["seed_runs"] if row["seed"] == scoring_seed]
    if len(runs) != 1:
        raise ValueError(f"Expected one all-channel checkpoint with scoring seed {scoring_seed}")
    source = runs[0]
    if checkpoint_sha256(source["checkpoint"]) != source["checkpoint_sha256"]:
        raise ValueError("All-channel source checkpoint differs from the search record")
    return candidate, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="experiments/paper_mode_dp/seed_42/checkpoints/final_deepened_parent.pth")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--search-dir", default="experiments/paper_mode_dp/seed_42/group_mode_multiseed_score_pilot_20261120")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--unpruned-control", action="store_true",
                        help="Start from the all-channel search candidate at the knee's scoring seed.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs-this-run", type=int, help="Optional pause after N epochs (for controlled resumption checks).")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or not 0 <= args.seed < 2**32 or (args.max_epochs_this_run is not None and args.max_epochs_this_run < 1):
        parser.error("Invalid epochs, learning rate, seed or per-run epoch limit")
    search = Path(args.search_dir)
    summary = json.loads((search / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((search / "config.json").read_text(encoding="utf-8"))
    data_provenance = dataset_identity(args.data_dir)
    require_compatible(config.get("dataset_provenance"), data_provenance, "Search configuration")
    if summary["status"] != "complete" or checkpoint_sha256(args.parent) != config["source_sha256"]:
        raise ValueError("Search incomplete or parent checkpoint differs")
    selected = next(p for p in summary["population"] if p["name"] == summary["selected_knee"])
    source_path = Path(summary["selected_checkpoint"])
    if source_path != Path(selected["checkpoint"]):
        raise ValueError("Search knee checkpoint does not match selected candidate")
    scoring_seed = selected["representative_seed"]
    if args.unpruned_control:
        selected, control = unpruned_search_source(search, scoring_seed)
        source_path = Path(control["checkpoint"])
        if len(control["history"]) != config["epochs"]:
            raise ValueError("All-channel warm-up epoch count differs from the search configuration")
    model, source = load_group_checkpoint(args.parent, source_path, DEVICE)
    require_compatible(source.get("dataset_provenance"), data_provenance, "Search checkpoint")
    if source["genome"] != selected["genome"] or (args.unpruned_control and source["seed"] != scoring_seed):
        raise ValueError("Source checkpoint does not match the candidate genome or scoring seed")
    source_hash = checkpoint_sha256(source_path)
    output = Path(args.output_dir)
    if args.resume:
        if not output.is_dir():
            raise FileNotFoundError(f"Cannot resume missing directory: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    state_path = checkpoints / "latest.pth"
    best_path = checkpoints / "best_final.pth"
    manifest_path = output / "manifest.json"
    run_config = {
        "parent": str(args.parent), "parent_sha256": config["source_sha256"],
        "search_dir": str(search), "selected_knee": summary["selected_knee"],
        "source_checkpoint": str(source_path), "source_checkpoint_sha256": source_hash,
        "source_representative_seed": selected["representative_seed"],
        "source_selection_score": selected["validation_accuracy"],
        "retrain_seed": args.seed, "epochs": args.epochs, "learning_rate": args.lr,
        "dataset_provenance": data_provenance,
        "optimizer": "SGD without momentum or weight decay", "batchnorm": "update running statistics",
        "data": "train and validation only; test not loaded",
        "best_policy": "validation accuracy, loss breaks ties, including inherited epoch 0",
        "scope": "exploratory small-search knee, not full paper MODE-DP",
        "resume_checkpoint_trust": "latest.pth contains Python/NumPy RNG state; load trusted local file only",
    }
    if args.unpruned_control:
        run_config.pop("selected_knee")
        run_config.pop("source_selection_score")
        run_config.update({
            "source_candidate": selected["name"], "source_representative_seed": scoring_seed,
            "source_validation_accuracy": control["validation_accuracy"],
            "matched_knee": summary["selected_knee"], "warmup_epochs": config["epochs"],
            "warmup_learning_rate": config["lr"], "scope": "unpruned matched-budget control",
        })
    set_seed(args.seed)
    train_loader, val_loader = get_dataloaders(seed=args.seed, data_dir=args.data_dir)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing resumable state: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if "dataset_provenance" not in state["config"]:
            require_compatible(None, data_provenance, "Legacy resume checkpoint")
            run_config.pop("dataset_provenance")
        if state["config"] != run_config or state["genome"] != source["genome"]:
            raise ValueError("Resume configuration or genome differs")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"], train_loader)
        history, best = state["history"], state["best"]
        best_state, completed = state["best_state"], state["completed_epochs"]
        initial = state["initial_validation"]
    else:
        loss, accuracy = evaluate(model, val_loader, criterion, DEVICE)
        if args.unpruned_control and (abs(accuracy - control["validation_accuracy"]) > 1e-12
                                     or abs(loss - control["validation_loss"]) > 1e-7):
            raise ValueError("All-channel source does not reproduce the recorded validation metrics")
        initial = {"loss": loss, "accuracy": accuracy}
        history, completed = [], 0
        best = {"epoch": 0, "validation_accuracy": accuracy, "validation_loss": loss}
        best_state = cpu_state(model)
        print(f"Initial validation: {accuracy:.4%}, loss={loss:.4f}", flush=True)

    def save_manifest(status):
        manifest = {"status": status, "pid": os.getpid(), "config": run_config,
                    "completed_epochs": completed, "initial_validation": initial, "best": best,
                    "history": history, "resume_checkpoint": str(state_path),
                    "best_final_checkpoint": str(best_path) if status == "complete" else None}
        atomic_write(manifest_path, lambda p: p.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))

    save_manifest("running")
    stop_at = min(args.epochs, completed + args.max_epochs_this_run) if args.max_epochs_this_run else args.epochs
    for epoch in range(completed + 1, stop_at + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "validation_loss": val_loss, "validation_accuracy": val_acc})
        if val_acc > best["validation_accuracy"] or (val_acc == best["validation_accuracy"] and val_loss < best["validation_loss"]):
            best = {"epoch": epoch, "validation_accuracy": val_acc, "validation_loss": val_loss}
            best_state = cpu_state(model)
        completed = epoch
        payload = {"config": run_config, "genome": source["genome"], "state_dict": cpu_state(model),
                   "optimizer": optimizer.state_dict(), "rng": get_rng_state(train_loader),
                   "history": history, "best": best, "best_state": best_state,
                   "completed_epochs": completed, "initial_validation": initial}
        atomic_write(state_path, lambda p: torch.save(payload, p))
        save_manifest("running")
        print(f"Epoch {epoch}/{args.epochs}: train={train_acc:.4%} val={val_acc:.4%} "
              f"val_loss={val_loss:.4f} best_epoch={best['epoch']} best={best['validation_accuracy']:.4%}", flush=True)

    if completed == args.epochs:
        payload = {"source_sha256": config["source_sha256"], "genome": source["genome"],
                   "state_dict": best_state, "best": best, "retrain_config": run_config}
        atomic_write(best_path, lambda p: torch.save(payload, p))
        save_manifest("complete")
        print(f"Completed retraining; best checkpoint: {best_path}", flush=True)
    else:
        save_manifest("paused_after_requested_epoch_limit")
        print(f"Stopped after {completed} epochs; resume with --resume.", flush=True)


if __name__ == "__main__":
    main()
