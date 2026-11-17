"""Run the paper-aligned MODE-DP automatic-deepening experiment.

This is a new, isolated experiment path.  It does not overwrite the earlier
ResNet-50-based D-DNN checkpoints or their results.
"""

import argparse
import json
from pathlib import Path

from algorithms.paper_deepening import run_automatic_deepening, train_with_early_stopping
from models.paper_mode_dp import PaperModeDPNet, load_mode_dp_checkpoint, save_mode_dp_checkpoint
from utils.train_utils import DEVICE, get_dataloaders, set_seed


ROOT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the paper-aligned MODE-DP automatic-deepening stage."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to experiments/paper_mode_dp/seed_<seed>.",
    )
    parser.add_argument(
        "--phase",
        choices=("initial", "deepening", "all"),
        default="all",
    )
    parser.add_argument("--initial-max-epochs", type=int, default=200)
    parser.add_argument("--initial-patience", type=int, default=5)
    parser.add_argument("--candidates-per-round", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--deepening-max-epochs", type=int, default=200)
    parser.add_argument("--deepening-patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved protocol without training.",
    )
    return parser.parse_args()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def initial_paths(output_dir):
    return (
        output_dir / "checkpoints" / "initial_parent.pth",
        output_dir / "results" / "initial_parent.json",
    )


def train_initial_parent(args, output_dir):
    """Train the documented four-block initial-network assumption."""
    checkpoint_path, result_path = initial_paths(output_dir)
    set_seed(args.seed)
    train_loader, validation_loader = get_dataloaders(seed=args.seed)
    model = PaperModeDPNet()
    print("\n===== Training paper MODE-DP initial DNN =====", flush=True)
    print(f"Architecture: {model.architecture_config()}", flush=True)
    model, training = train_with_early_stopping(
        model,
        train_loader,
        validation_loader,
        learning_rate=args.learning_rate,
        patience=args.initial_patience,
        max_epochs=args.initial_max_epochs,
        device=DEVICE,
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_mode_dp_checkpoint(
        model.cpu(),
        checkpoint_path,
        extra={"stage": "initial_parent", "seed": args.seed, "training": training},
    )
    result = {
        "stage": "initial_parent",
        "seed": args.seed,
        "checkpoint": str(checkpoint_path),
        "architecture": model.architecture_config(),
        "training": training,
    }
    save_json(result_path, result)
    print(f"Initial parent saved to: {checkpoint_path}", flush=True)
    return model, result


def main():
    args = parse_args()
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT_DIR / "experiments" / "paper_mode_dp" / f"seed_{args.seed}"
    )
    checkpoint_path, result_path = initial_paths(output_dir)
    protocol = {
        "seed": args.seed,
        "output_dir": str(output_dir),
        "explicit_paper_parameters": {
            "candidates_per_round": args.candidates_per_round,
            "residual_layers_per_random_block": [4, 12],
            "filters_per_random_block": [8, 64],
            "sgd_learning_rate": args.learning_rate,
            "early_stopping_no_improvement_epochs": args.deepening_patience,
            "stop_after_consecutive_unimproved_blocks": 2,
        },
        "implementation_assumptions": {
            "initial_network": "four residual blocks with 32 filters and four residual layers each; downsampling False, True, True, True",
            "maximum_training_epochs": {
                "initial": args.initial_max_epochs,
                "deepening_candidate": args.deepening_max_epochs,
            },
        },
    }
    save_json(output_dir / "protocol.json", protocol)

    print("===== Paper-aligned MODE-DP automatic-deepening protocol =====")
    print(json.dumps(protocol, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run only; no training started.")
        return

    if args.phase in ("initial", "all"):
        parent_model, _ = train_initial_parent(args, output_dir)
    else:
        if not checkpoint_path.exists() or not result_path.exists():
            raise FileNotFoundError(
                "Initial parent is missing. Run --phase initial or --phase all first."
            )
        parent_model, _ = load_mode_dp_checkpoint(checkpoint_path, device=DEVICE)

    if args.phase in ("deepening", "all"):
        final_model, summary = run_automatic_deepening(
            parent_model,
            output_dir,
            base_seed=args.seed,
            candidates_per_round=args.candidates_per_round,
            max_rounds=args.max_rounds,
            learning_rate=args.learning_rate,
            patience=args.deepening_patience,
            max_epochs=args.deepening_max_epochs,
            device=DEVICE,
        )
        final_checkpoint = output_dir / "checkpoints" / "final_deepened_parent.pth"
        save_mode_dp_checkpoint(final_model.cpu(), final_checkpoint, extra={"stage": "deepening_final", "seed": args.seed})
        summary["final_checkpoint"] = str(final_checkpoint)
        save_json(output_dir / "results" / "deepening_summary.json", summary)
        print(f"Deepening completed; final checkpoint: {final_checkpoint}")


if __name__ == "__main__":
    main()
