"""Re-run only D-DNN search rounds with a distinct deterministic seed per round."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROOT_DIR / "experiments" / "multiseed"
CORRECTED_DIR_NAME = "deepening_roundseed"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Re-run D-DNN candidate searches using base_seed + round_index."
        )
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 52, 62))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run training. Without this flag, validate inputs and print the plan."
    )
    return parser.parse_args()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def initial_parent_checkpoint(seed):
    original_dir = EXPERIMENT_ROOT / f"seed_{seed}" / "deepening"
    initial_result = (
        original_dir / "results" / f"initial_parent_seed_{seed}_results.json"
    )
    if not initial_result.exists():
        raise FileNotFoundError(f"Missing initial-parent result: {initial_result}")

    checkpoint = Path(load_json(initial_result)["checkpoint_path"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing initial-parent checkpoint: {checkpoint}")
    return checkpoint


def print_plan(seeds, rounds):
    print("Corrected D-DNN rerun plan:")
    for seed in seeds:
        checkpoint = initial_parent_checkpoint(seed)
        result_dir = EXPERIMENT_ROOT / f"seed_{seed}" / CORRECTED_DIR_NAME
        print(f"  base seed {seed}: reuse {checkpoint}")
        for round_index in range(1, rounds + 1):
            print(f"    round {round_index}: training seed {seed + round_index}")
        print(f"    output: {result_dir}")


def run_stage(name, command, completed_path, manifest, manifest_path):
    if completed_path.exists():
        print(f"[skip] {name}: {completed_path}", flush=True)
        manifest["stages"][name] = "already_complete"
        write_json(manifest_path, manifest)
        return

    print(f"[start] {name}", flush=True)
    manifest["stages"][name] = "running"
    write_json(manifest_path, manifest)
    subprocess.run(command, cwd=ROOT_DIR, check=True)
    if not completed_path.exists():
        raise RuntimeError(f"{name} ended without producing {completed_path}")
    manifest["stages"][name] = "complete"
    write_json(manifest_path, manifest)
    print(f"[done] {name}", flush=True)


def run_seed(base_seed, rounds):
    corrected_dir = (
        EXPERIMENT_ROOT / f"seed_{base_seed}" / CORRECTED_DIR_NAME
    )
    manifest_path = corrected_dir / "run_manifest.json"
    manifest = {
        "base_seed": base_seed,
        "round_seeds": [base_seed + index for index in range(1, rounds + 1)],
        "reused_initial_parent_checkpoint": str(initial_parent_checkpoint(base_seed)),
        "status": "running",
        "stages": {},
    }
    write_json(manifest_path, manifest)

    parent_checkpoint = initial_parent_checkpoint(base_seed)
    parent_blocks = 0

    try:
        for round_index in range(1, rounds + 1):
            round_seed = base_seed + round_index
            result_path = (
                corrected_dir / "results" /
                f"round_{round_index}_seed_{base_seed}_results.json"
            )
            run_stage(
                f"deepening_round_{round_index}",
                [
                    sys.executable,
                    "train_deepening.py",
                    "--seed", str(round_seed),
                    "--base-seed", str(base_seed),
                    "--round-index", str(round_index),
                    "--parent-blocks", str(parent_blocks),
                    "--parent-checkpoint", str(parent_checkpoint),
                    "--checkpoint-dir", str(corrected_dir),
                ],
                result_path,
                manifest,
                manifest_path,
            )
            round_result = load_json(result_path)
            parent_checkpoint = Path(round_result["parent_checkpoint_path"])
            parent_blocks = round_result["parent_blocks_after"]

        final_result_path = corrected_dir / "results" / "final_results.json"
        run_stage(
            "deepening_test_evaluation",
            [
                sys.executable,
                "evaluate_deepening_test.py",
                "--checkpoint", str(parent_checkpoint),
                "--residual-blocks", str(parent_blocks),
                "--result-dir", str(corrected_dir / "results"),
                "--seed", str(base_seed),
            ],
            final_result_path,
            manifest,
            manifest_path,
        )
    except Exception:
        manifest["status"] = "failed"
        write_json(manifest_path, manifest)
        raise

    manifest["status"] = "complete"
    write_json(manifest_path, manifest)


def main():
    args = parse_args()
    if args.rounds <= 0:
        raise ValueError("--rounds 必须大于 0")

    print_plan(args.seeds, args.rounds)
    if not args.execute:
        print("Dry run only. Pass --execute to begin the corrected rerun.")
        return

    for seed in args.seeds:
        run_seed(seed, args.rounds)


if __name__ == "__main__":
    main()
