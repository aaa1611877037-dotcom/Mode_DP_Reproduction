"""Automatic-deepening search following the published MODE-DP procedure.

The search uses the explicit paper settings where they are reported: ten
random residual-block candidates per round, SGD with learning rate 0.001, and
early stopping after five validation epochs without improvement.  A maximum
epoch cap is recorded because the paper does not state one.
"""

import json
import random
from pathlib import Path

import torch
import torch.nn as nn

from models.paper_mode_dp import load_mode_dp_checkpoint, save_mode_dp_checkpoint
from algorithms.group_genome import checkpoint_sha256
from utils.atomic_io import atomic_write
from utils.train_utils import DEVICE, evaluate, get_dataloaders, set_seed, train_one_epoch


def make_random_block_spec(rng, min_layers=4, max_layers=12, min_channels=8, max_channels=64):
    """Sample the three random residual-block properties stated in the paper."""
    if min_layers <= 0 or min_channels <= 0:
        raise ValueError("Residual-block lower bounds must be positive")
    if min_layers > max_layers or min_channels > max_channels:
        raise ValueError("Residual-block lower bound exceeds upper bound")
    return {
        "num_layers": rng.randint(min_layers, max_layers),
        "out_channels": rng.randint(min_channels, max_channels),
        "downsample": bool(rng.randint(0, 1)),
    }


def checkpoint_cpu_state(model):
    """Clone a model state dictionary without retaining GPU storage."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def train_with_early_stopping(
    model,
    train_loader,
    val_loader,
    *,
    learning_rate=0.001,
    patience=5,
    max_epochs=200,
    device=DEVICE,
):
    """Train with the paper's validation-accuracy stopping criterion."""
    if patience <= 0 or max_epochs <= 0:
        raise ValueError("patience and max_epochs must be positive")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    best_state = None
    history = []

    for epoch in range(1, max_epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })

        improved = (
            val_accuracy > best_accuracy
            or (val_accuracy == best_accuracy and val_loss < best_loss)
        )
        if improved:
            best_accuracy = val_accuracy
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = checkpoint_cpu_state(model)
        else:
            stale_epochs += 1

        print(
            f"Epoch [{epoch}/{max_epochs}] "
            f"train_acc={train_accuracy:.4%} val_acc={val_accuracy:.4%} "
            f"val_loss={val_loss:.4f} stale={stale_epochs}/{patience}",
            flush=True,
        )
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss,
        "epochs_completed": len(history),
        "stopped_early": stale_epochs >= patience,
        "history": history,
    }


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_automatic_deepening(
    parent_model,
    output_dir,
    *,
    base_seed,
    candidates_per_round=10,
    max_rounds=10,
    learning_rate=0.001,
    patience=5,
    max_epochs=200,
    device=DEVICE,
    data_dir=None,
    dataset_provenance=None,
    resume=False,
    max_candidates_this_run=None,
    initial_checkpoint=None,
):
    """Run the automatic-deepening stage and return the selected parent model.

    Each candidate is an independent random block added to the same parent in
    a given round.  The candidate with the highest validation accuracy replaces
    its parent only when it improves it.  Search stops after two unsuccessful
    deepening rounds, matching the paper's stated stopping condition.
    """
    if candidates_per_round <= 0 or max_rounds <= 0:
        raise ValueError("candidates_per_round and max_rounds must be positive")

    output_dir = Path(output_dir)
    candidate_dir = output_dir / "candidates"
    checkpoint_dir = output_dir / "checkpoints"
    result_dir = output_dir / "results"
    for directory in (candidate_dir, checkpoint_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if max_candidates_this_run is not None and max_candidates_this_run < 1:
        raise ValueError("max_candidates_this_run must be positive")
    initial_checkpoint = Path(initial_checkpoint or checkpoint_dir / "initial_parent.pth")
    state_path = output_dir / "deepening_state.json"
    config = {"base_seed": base_seed, "candidates_per_round": candidates_per_round,
              "max_rounds": max_rounds, "learning_rate": learning_rate, "patience": patience,
              "max_epochs": max_epochs, "dataset_provenance": dataset_provenance,
              "initial_checkpoint": str(initial_checkpoint), "initial_sha256": checkpoint_sha256(initial_checkpoint),
              "torch": str(torch.__version__), "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    _, validation_loader = get_dataloaders(seed=base_seed, data_dir=data_dir)
    criterion = nn.CrossEntropyLoss()
    consecutive_non_improvements = 0
    round_results = []
    candidates = []
    round_index = 1
    current_parent_path = initial_checkpoint
    current_parent_hash = config["initial_sha256"]

    def persist(status="running"):
        state = {"version": 1, "status": status, "config": config, "round_index": round_index,
                 "consecutive_non_improvements": consecutive_non_improvements, "rounds": round_results,
                 "candidates": candidates, "parent_checkpoint": str(current_parent_path),
                 "parent_sha256": current_parent_hash}
        atomic_write(state_path, lambda p: p.write_text(json.dumps(state, indent=2), encoding="utf-8"))

    if resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["version"] != 1 or state["config"] != config:
            raise ValueError("Deepening configuration, source, dataset or runtime differs from saved state")
        round_index, candidates = state["round_index"], state["candidates"]
        round_results = state["rounds"]
        consecutive_non_improvements = state["consecutive_non_improvements"]
        current_parent_path, current_parent_hash = Path(state["parent_checkpoint"]), state["parent_sha256"]
        if checkpoint_sha256(current_parent_path) != current_parent_hash:
            raise ValueError("Deepening parent checkpoint changed")
        for candidate in candidates:
            if checkpoint_sha256(candidate["checkpoint"]) != candidate["checkpoint_sha256"]:
                raise ValueError("Deepening candidate checkpoint changed")
        parent_model, _ = load_mode_dp_checkpoint(current_parent_path, device=device)
    else:
        if state_path.exists():
            raise FileExistsError("Deepening state already exists; use --resume or a new output directory")
        persist()
    completed_this_run = 0
    parent_model = parent_model.to(device)

    while round_index <= max_rounds and consecutive_non_improvements < 2:
        parent_loss, parent_accuracy = evaluate(
            parent_model, validation_loader, criterion, device
        )
        print(
            f"\n===== Paper MODE-DP deepening round {round_index} =====\n"
            f"Parent validation accuracy: {parent_accuracy:.4%}; "
            f"loss: {parent_loss:.4f}",
            flush=True,
        )

        for candidate_index in range(len(candidates) + 1, candidates_per_round + 1):
            candidate_seed = base_seed + round_index * 1_000 + candidate_index
            rng = random.Random(candidate_seed)
            spec = make_random_block_spec(rng)
            set_seed(candidate_seed)
            train_loader, candidate_val_loader = get_dataloaders(seed=candidate_seed, data_dir=data_dir)
            candidate_model = parent_model.cpu().with_added_block(spec)

            print(
                f"\nCandidate {candidate_index}/{candidates_per_round}: "
                f"seed={candidate_seed}, spec={spec}",
                flush=True,
            )
            candidate_model, training = train_with_early_stopping(
                candidate_model,
                train_loader,
                candidate_val_loader,
                learning_rate=learning_rate,
                patience=patience,
                max_epochs=max_epochs,
                device=device,
            )
            checkpoint_path = candidate_dir / (
                f"round_{round_index:02d}_candidate_{candidate_index:02d}.pth"
            )
            extra = {"round_index": round_index, "candidate_index": candidate_index, "seed": candidate_seed, "block_spec": spec, "training": training, "dataset_provenance": dataset_provenance}
            atomic_write(checkpoint_path, lambda p: save_mode_dp_checkpoint(candidate_model.cpu(), p, extra=extra))
            result = {
                "candidate_index": candidate_index,
                "seed": candidate_seed,
                "block_spec": spec,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256(checkpoint_path),
                "architecture": candidate_model.architecture_config(),
                "training": training,
            }
            candidates.append(result)
            del candidate_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            completed_this_run += 1
            persist()
            if max_candidates_this_run is not None and completed_this_run >= max_candidates_this_run:
                persist("paused")
                print("Paused at a completed deepening-candidate boundary.", flush=True)
                return None, None

        best_result = max(candidates, key=lambda c: (c["training"]["best_validation_accuracy"], -c["training"]["best_validation_loss"]))

        improved = (
            best_result["training"]["best_validation_accuracy"] > parent_accuracy
            or (
                best_result["training"]["best_validation_accuracy"] == parent_accuracy
                and best_result["training"]["best_validation_loss"] < parent_loss
            )
        )
        if improved:
            parent_model, _ = load_mode_dp_checkpoint(best_result["checkpoint"], device=device)
            consecutive_non_improvements = 0
            selected = f"candidate_{best_result['candidate_index']:02d}"
        else:
            consecutive_non_improvements += 1
            selected = "original_parent"

        parent_checkpoint = checkpoint_dir / f"parent_after_round_{round_index:02d}.pth"
        parent_extra = {"round_index": round_index, "selected": selected, "improved": improved, "dataset_provenance": dataset_provenance}
        atomic_write(parent_checkpoint, lambda p: save_mode_dp_checkpoint(parent_model.cpu(), p, extra=parent_extra))
        parent_model = parent_model.to(device)
        round_result = {
            "round_index": round_index,
            "base_seed": base_seed,
            "parent_validation_accuracy": parent_accuracy,
            "parent_validation_loss": parent_loss,
            "candidates": candidates,
            "best_candidate": best_result["candidate_index"],
            "selected": selected,
            "improved": improved,
            "consecutive_non_improvements": consecutive_non_improvements,
            "parent_checkpoint": str(parent_checkpoint),
        }
        save_json(result_dir / f"round_{round_index:02d}.json", round_result)
        round_results.append(round_result)
        current_parent_path = parent_checkpoint
        current_parent_hash = checkpoint_sha256(parent_checkpoint)
        round_index += 1
        candidates = []
        persist()

    summary = {
        "base_seed": base_seed,
        "dataset_provenance": dataset_provenance,
        "paper_parameters": {
            "candidates_per_round": candidates_per_round,
            "layers_per_random_block": [4, 12],
            "filters_per_random_block": [8, 64],
            "learning_rate": learning_rate,
            "early_stopping_patience": patience,
        },
        "implementation_safety_cap_max_epochs": max_epochs,
        "rounds": round_results,
        "final_architecture": parent_model.architecture_config(),
    }
    save_json(result_dir / "deepening_summary.json", summary)
    persist("complete")
    return parent_model, summary
