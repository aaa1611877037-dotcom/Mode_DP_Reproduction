"""Sequentially retrain the fixed exploratory knee with additional seeds.

The original completed seed is a reference, not rerun. Each new run uses its
own output and checkpoint directory and the same source weights/settings.
This launcher does not evaluate or load the test split.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from retrain_group_knee import atomic_write


ROOT = Path(__file__).resolve().parent


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_compatible(reference, candidate, seed):
    if candidate["status"] != "complete" or candidate["completed_epochs"] != reference["config"]["epochs"]:
        raise ValueError(f"Seed {seed} training is incomplete")
    if candidate["config"]["retrain_seed"] != seed:
        raise ValueError(f"Seed mismatch for {seed}")
    keys = ("parent_sha256", "source_checkpoint_sha256", "selected_knee", "epochs", "learning_rate",
            "optimizer", "batchnorm", "data", "best_policy", "scope")
    for key in keys:
        if reference["config"][key] != candidate["config"][key]:
            raise ValueError(f"Seed {seed} config differs at {key}")
    if reference["config"].get("dataset_provenance") != candidate["config"].get("dataset_provenance"):
        raise ValueError(f"Seed {seed} dataset provenance differs")
    if not Path(candidate["best_final_checkpoint"]).is_file():
        raise FileNotFoundError(f"Missing final checkpoint for seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="experiments/paper_mode_dp/seed_42/knee_retrain_seed_72_20261120/manifest.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[82, 92])
    args = parser.parse_args()
    reference_path = Path(args.reference).resolve()
    reference = load_manifest(reference_path)
    reference_seed = reference["config"]["retrain_seed"]
    if (reference["status"] != "complete" or reference["completed_epochs"] != reference["config"]["epochs"]
            or not args.seeds or len(args.seeds) != len(set(args.seeds))
            or reference_seed in args.seeds or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        raise ValueError("Reference must be complete and additional seeds must be valid and distinct")
    verify_compatible(reference, reference, reference_seed)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {"reference_manifest": str(reference_path), "reference_seed": reference_seed,
              "additional_seeds": args.seeds, "epochs": reference["config"]["epochs"],
              "learning_rate": reference["config"]["learning_rate"],
              "source_checkpoint_sha256": reference["config"]["source_checkpoint_sha256"],
              "scope": "same fixed genome, initialization and data split; distinct retraining seeds; validation only"}
    progress_path = output / "progress.json"
    progress = {"status": "running", "pid": os.getpid(), "config": config,
                "runs": [{"seed": reference_seed, "status": "complete", "manifest": str(reference_path),
                          "best": reference["best"]}]}

    def save():
        atomic_write(progress_path, lambda p: p.write_text(json.dumps(progress, indent=2), encoding="utf-8"))

    save()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        for seed in args.seeds:
            stage = output / f"seed_{seed}"
            log = output / f"seed_{seed}.stdout.log"
            err = output / f"seed_{seed}.stderr.log"
            run = {"seed": seed, "status": "running", "manifest": str(stage / "manifest.json"),
                   "stdout_log": str(log), "stderr_log": str(err)}
            progress["runs"].append(run)
            save()
            command = [sys.executable, "-u", str(ROOT / "retrain_group_knee.py"),
                       "--parent", reference["config"]["parent"], "--search-dir", reference["config"]["search_dir"],
                       "--output-dir", str(stage), "--seed", str(seed),
                       "--epochs", str(config["epochs"]), "--lr", str(config["learning_rate"])]
            if reference["config"].get("dataset_provenance"):
                command.extend(["--data-dir", reference["config"]["dataset_provenance"]["path"]])
            print(f"[start] seed={seed}", flush=True)
            with log.open("x", encoding="utf-8") as out_file, err.open("x", encoding="utf-8") as err_file:
                subprocess.run(command, cwd=ROOT, env=env, stdout=out_file, stderr=err_file, check=True)
            candidate = load_manifest(stage / "manifest.json")
            verify_compatible(reference, candidate, seed)
            run.update({"status": "complete", "best": candidate["best"]})
            save()
            print(f"[done] seed={seed} best_val={candidate['best']['validation_accuracy']:.4%}", flush=True)
    except Exception as exc:
        if progress["runs"][-1]["status"] == "running":
            progress["runs"][-1]["status"] = "failed"
            progress["runs"][-1]["error"] = str(exc)
        progress["status"] = "failed"
        save()
        raise
    progress["status"] = "complete"
    save()
    print(f"Complete: {progress_path}", flush=True)


if __name__ == "__main__":
    main()
