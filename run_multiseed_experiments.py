"""Run the full MODE-DP protocol in isolated directories for each seed."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROOT_DIR / "experiments" / "multiseed"
BASELINE_SCRIPTS = (
    ("resnet50", "train_resnet50.py"),
    ("mobilenetv3", "train_mobilenetv3.py"),
    ("densenet121", "train_densenet121.py"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run independent MODE-DP reproductions for multiple seeds."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 52, 62))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run training. Without this flag, print the planned protocol only."
    )
    return parser.parse_args()


def write_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def run_stage(name, command, complete_path, manifest, manifest_path, env):
    if complete_path.exists():
        print(f"[skip] {name}: {complete_path}", flush=True)
        manifest["stages"][name] = "already_complete"
        write_manifest(manifest_path, manifest)
        return

    print(f"[start] {name}", flush=True)
    manifest["stages"][name] = "running"
    write_manifest(manifest_path, manifest)
    subprocess.run(command, cwd=ROOT_DIR, env=env, check=True)
    if not complete_path.exists():
        raise RuntimeError(f"{name} ended without producing {complete_path}")
    manifest["stages"][name] = "complete"
    write_manifest(manifest_path, manifest)
    print(f"[done] {name}", flush=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_seed(seed, rounds):
    seed_root = EXPERIMENT_ROOT / f"seed_{seed}"
    deepening_dir = seed_root / "deepening"
    manifest_path = seed_root / "run_manifest.json"
    manifest = {
        "seed": seed,
        "rounds": rounds,
        "status": "running",
        "stages": {},
    }
    write_manifest(manifest_path, manifest)

    env = os.environ.copy()
    env.update({
        "MODE_DP_SEED": str(seed),
        "MODE_DP_RUN_ROOT": str(seed_root),
    })

    try:
        for model_name, script_name in BASELINE_SCRIPTS:
            result_path = seed_root / model_name / "results" / "final_results.json"
            run_stage(
                model_name,
                [sys.executable, script_name],
                result_path,
                manifest,
                manifest_path,
                env,
            )

        resnet_checkpoint = (
            seed_root / "resnet50" / "checkpoints" / "best_resnet50.pth"
        )
        initial_result_path = (
            deepening_dir / "results" / f"initial_parent_seed_{seed}_results.json"
        )
        run_stage(
            "initial_parent",
            [
                sys.executable,
                "train_initial_parent.py",
                "--seed", str(seed),
                "--resnet-checkpoint", str(resnet_checkpoint),
                "--checkpoint-dir", str(deepening_dir / "checkpoints"),
            ],
            initial_result_path,
            manifest,
            manifest_path,
            env,
        )

        initial_result = load_json(initial_result_path)
        parent_checkpoint = Path(initial_result["checkpoint_path"])
        parent_blocks = 0

        for round_index in range(1, rounds + 1):
            round_seed = seed + round_index
            round_result_path = (
                deepening_dir / "results" /
                f"round_{round_index}_seed_{seed}_results.json"
            )
            run_stage(
                f"deepening_round_{round_index}",
                [
                    sys.executable,
                    "train_deepening.py",
                    "--seed", str(round_seed),
                    "--base-seed", str(seed),
                    "--round-index", str(round_index),
                    "--parent-blocks", str(parent_blocks),
                    "--parent-checkpoint", str(parent_checkpoint),
                    "--checkpoint-dir", str(deepening_dir),
                ],
                round_result_path,
                manifest,
                manifest_path,
                env,
            )
            round_result = load_json(round_result_path)
            parent_checkpoint = Path(round_result["parent_checkpoint_path"])
            parent_blocks = round_result["parent_blocks_after"]

        final_result_path = deepening_dir / "results" / "final_results.json"
        run_stage(
            "deepening_test_evaluation",
            [
                sys.executable,
                "evaluate_deepening_test.py",
                "--checkpoint", str(parent_checkpoint),
                "--residual-blocks", str(parent_blocks),
                "--result-dir", str(deepening_dir / "results"),
                "--seed", str(seed),
            ],
            final_result_path,
            manifest,
            manifest_path,
            env,
        )
    except Exception:
        manifest["status"] = "failed"
        write_manifest(manifest_path, manifest)
        raise

    manifest["status"] = "complete"
    write_manifest(manifest_path, manifest)


def print_plan(seeds, rounds):
    print("Planned independent runs:")
    for seed in seeds:
        print(f"  seed {seed}: 3 baselines, initial parent, {rounds} D-DNN rounds, test")
        print(f"    output: {EXPERIMENT_ROOT / f'seed_{seed}'}")


def main():
    args = parse_args()
    if args.rounds <= 0:
        raise ValueError("--rounds 必须大于 0")
    print_plan(args.seeds, args.rounds)
    if not args.execute:
        print("Dry run only. Pass --execute to begin training.")
        return

    for seed in args.seeds:
        run_seed(seed, args.rounds)


if __name__ == "__main__":
    main()
