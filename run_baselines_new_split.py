"""Sequentially train three baseline architectures and seeds, without testing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from algorithms.group_genome import checkpoint_sha256
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity


ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2), encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("resnet50", "mobilenetv3", "densenet121"),
                        default=["resnet50", "mobilenetv3", "densenet121"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds) or not args.seeds
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds) or args.epochs < 1 or args.lr <= 0):
        parser.error("Distinct models/seeds, positive epochs and positive learning rate required")
    data = dataset_identity(args.data_dir)
    config = {"dataset_provenance": data, "models": args.models, "seeds": args.seeds,
              "epochs": args.epochs, "learning_rate": args.lr,
              "scope": "random initialization; train/validation only; no test model evaluation"}
    out = args.output_dir.resolve()
    progress_path = out / "progress.json"
    if args.resume:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["config"] != config:
            raise ValueError("Queue settings or dataset changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        progress = {"status": "running", "pid": os.getpid(), "config": config, "runs": []}
    progress["status"], progress["pid"] = "running", os.getpid()
    write_json(progress_path, progress)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        for model in args.models:
            for seed in args.seeds:
                stage = out / model / f"seed_{seed}"
                matching = [r for r in progress["runs"] if r["model"] == model and r["seed"] == seed]
                if len(matching) > 1:
                    raise ValueError("Duplicate queue entry")
                if matching and matching[0]["status"] == "complete":
                    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
                    if manifest["status"] != "complete" or checkpoint_sha256(manifest["best_checkpoint"]) != matching[0]["checkpoint_sha256"]:
                        raise ValueError("Completed baseline checkpoint or manifest changed")
                    continue
                if matching:
                    run = matching[0]
                    if stage.exists() and not (stage / "checkpoints/latest.pth").exists():
                        raise FileNotFoundError(f"No resumable epoch checkpoint for {stage}; inspect before restarting")
                else:
                    if stage.exists():
                        raise FileExistsError(f"Unexpected existing stage: {stage}")
                    run = {"model": model, "seed": seed, "status": "pending", "manifest": str(stage / "manifest.json")}
                    progress["runs"].append(run)
                stage.parent.mkdir(parents=True, exist_ok=True)
                log, err = stage.parent / f"seed_{seed}.stdout.log", stage.parent / f"seed_{seed}.stderr.log"
                run.update({"status": "running", "stdout_log": str(log), "stderr_log": str(err)})
                progress.pop("error", None)
                write_json(progress_path, progress)
                command = [sys.executable, "-B", "-u", str(ROOT / "train_baseline_new_split.py"),
                           "--model", model, "--seed", str(seed), "--data-dir", args.data_dir,
                           "--output-dir", str(stage), "--epochs", str(args.epochs), "--lr", str(args.lr)]
                if matching and stage.exists():
                    command.append("--resume")
                print(f"[start] {model} seed={seed}", flush=True)
                with log.open("a" if matching else "x", encoding="utf-8") as stdout, err.open("a" if matching else "x", encoding="utf-8") as stderr:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, check=True)
                manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
                if (manifest["status"] != "complete" or manifest["completed_epochs"] != args.epochs or
                        manifest["config"]["model"] != model or manifest["config"]["seed"] != seed or
                        manifest["config"]["dataset_provenance"] != data):
                    raise ValueError("Completed baseline manifest differs from queue configuration")
                run.update({"status": "complete", "best": manifest["best"],
                            "checkpoint_sha256": checkpoint_sha256(manifest["best_checkpoint"])})
                write_json(progress_path, progress)
                print(f"[done] {model} seed={seed}", flush=True)
    except Exception as exc:
        progress["status"] = "failed"
        progress["error"] = str(exc)
        write_json(progress_path, progress)
        raise
    progress["status"] = "complete"
    write_json(progress_path, progress)
    print("All baseline training complete; test set not evaluated.", flush=True)


if __name__ == "__main__":
    main()
