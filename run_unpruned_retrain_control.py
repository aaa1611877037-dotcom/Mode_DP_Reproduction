"""Run matched-budget retraining of the all-channel search candidate."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from algorithms.group_genome import checkpoint_sha256
from retrain_group_knee import unpruned_search_source
from run_retrain_multiseed import load_manifest, verify_compatible
from utils.atomic_io import atomic_write


ROOT = Path(__file__).resolve().parent
MATCHED_FIELDS = ("parent_sha256", "epochs", "learning_rate", "dataset_provenance",
                  "optimizer", "batchnorm", "data", "best_policy", "source_representative_seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-progress", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    reference_progress = load_manifest(args.reference_progress)
    references = [load_manifest(run["manifest"]) for run in reference_progress["runs"]]
    seeds = [run["seed"] for run in reference_progress["runs"]]
    if reference_progress["status"] != "complete" or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Reference queue must be complete with distinct seeds")
    first = references[0]
    reference = first["config"]
    for manifest, seed in zip(references, seeds):
        verify_compatible(first, manifest, seed)
        if manifest["config"]["source_representative_seed"] != reference["source_representative_seed"]:
            raise ValueError("Pruned reference scoring seeds differ")

    search = Path(reference["search_dir"])
    summary = load_manifest(search / "summary.json")
    search_config = load_manifest(search / "config.json")
    if (summary["status"] != "complete" or summary["selected_knee"] != reference["selected_knee"]
            or Path(summary["selected_checkpoint"]).resolve() != Path(reference["source_checkpoint"]).resolve()
            or checkpoint_sha256(summary["selected_checkpoint"]) != reference["source_checkpoint_sha256"]
            or search_config["source_sha256"] != reference["parent_sha256"]):
        raise ValueError("Search result differs from the pruned reference")
    candidate, source = unpruned_search_source(search, reference["source_representative_seed"])
    if len(source["history"]) != search_config["epochs"]:
        raise ValueError("All-channel warm-up epoch count differs from the search configuration")
    data_path = reference["dataset_provenance"]["path"]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runs = [{"seed": seed, "status": "pending", "manifest": str(output / f"seed_{seed}/manifest.json"),
             "stdout_log": str(output / f"seed_{seed}.stdout.log"),
             "stderr_log": str(output / f"seed_{seed}.stderr.log")} for seed in seeds]
    progress = {
        "status": "running", "pid": os.getpid(), "runs": runs,
        "config": {"reference_progress": str(args.reference_progress.resolve()),
                   "reference_checkpoints": [m["best_final_checkpoint"] for m in references],
                   "matched_knee": summary["selected_knee"], "source_candidate": candidate["name"],
                   "source_checkpoint": source["checkpoint"], "source_checkpoint_sha256": source["checkpoint_sha256"],
                   "warmup_epochs": search_config["epochs"], "warmup_learning_rate": search_config["lr"],
                   **{field: reference[field] for field in MATCHED_FIELDS}},
    }

    def save():
        atomic_write(output / "progress.json", lambda p: p.write_text(json.dumps(progress, indent=2), encoding="utf-8"))

    save()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for run in runs:
        seed = run["seed"]
        stage = Path(run["manifest"]).parent
        run["status"] = "running"
        save()
        command = [sys.executable, "-B", "-u", str(ROOT / "retrain_group_knee.py"),
                   "--unpruned-control", "--parent", reference["parent"], "--search-dir", str(search),
                   "--data-dir", data_path, "--output-dir", str(stage), "--seed", str(seed),
                   "--epochs", str(reference["epochs"]), "--lr", str(reference["learning_rate"])]
        try:
            with Path(run["stdout_log"]).open("x", encoding="utf-8") as stdout, Path(run["stderr_log"]).open("x", encoding="utf-8") as stderr:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, check=True)
            manifest = load_manifest(run["manifest"])
            settings = manifest["config"]
            if (manifest["status"] != "complete" or manifest["completed_epochs"] != reference["epochs"]
                    or settings["retrain_seed"] != seed or settings["scope"] != "unpruned matched-budget control"
                    or settings["source_checkpoint_sha256"] != source["checkpoint_sha256"]
                    or any(settings[field] != reference[field] for field in MATCHED_FIELDS)):
                raise ValueError(f"Control configuration differs for seed {seed}")
            run.update(status="complete", best=manifest["best"],
                       checkpoint_sha256=checkpoint_sha256(manifest["best_final_checkpoint"]))
        except Exception as exc:
            run.update(status="failed", error=str(exc))
            progress["status"] = "failed"
            save()
            raise
        save()
        print(f"Completed unpruned control seed={seed}", flush=True)
    progress["status"] = "complete"
    save()
    print(f"Completed all unpruned controls: {output}", flush=True)


if __name__ == "__main__":
    main()
