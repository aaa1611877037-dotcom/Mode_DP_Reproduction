"""Compare uninterrupted and resumed candidate-boundary smoke runs."""
import json
from pathlib import Path

import torch


ROOT = Path("experiments/paper_mode_dp/split_exact_groups_20261121")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal_tensors(path1, path2):
    a = torch.load(path1, map_location="cpu", weights_only=False)["state_dict"]
    b = torch.load(path2, map_location="cpu", weights_only=False)["state_dict"]
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def mode_comparison(other):
    full = ROOT / "resume_check_mode_full"
    resumed = ROOT / other
    a, b = read(full / "search_state.json"), read(resumed / "search_state.json")
    rows = []
    for x, y in zip(a["records"], b["records"]):
        keys = ("name", "parent_name", "genome", "objectives", "validation_accuracy", "validation_loss", "history", "cached_from")
        rows.append(all(x.get(k) == y.get(k) for k in keys) and len(x["seed_runs"]) == len(y["seed_runs"]) and
                    all(equal_tensors(i["checkpoint"], j["checkpoint"]) for i, j in zip(x["seed_runs"], y["seed_runs"])))
    return {"complete": a["status"] == b["status"] == "complete",
            "candidate_count_matches": len(a["records"]) == len(b["records"]),
            "all_genomes_metrics_histories_and_model_tensors_match": all(rows),
            "selected_populations_and_generations_match": a["population"] == b["population"] and a["generations"] == b["generations"],
            "evolution_rngs_match": a["rng"] == b["rng"] and a["rounding_rng"] == b["rounding_rng"],
            "selected_knee_matches": read(full / "summary.json")["selected_knee"] == read(resumed / "summary.json")["selected_knee"]}


def deep_comparison():
    full, resumed = ROOT / "resume_check_deep_full", ROOT / "resume_check_deep_paused"
    a, b = read(full / "deepening_state.json"), read(resumed / "deepening_state.json")
    x, y = a["rounds"][0], b["rounds"][0]
    comparisons = []
    for p, q in zip(x["candidates"], y["candidates"]):
        comparisons.append(all(p[k] == q[k] for k in ("candidate_index", "seed", "block_spec", "architecture", "training"))
                           and equal_tensors(p["checkpoint"], q["checkpoint"]))
    return {"complete": a["status"] == b["status"] == "complete",
            "candidate_count_matches": len(x["candidates"]) == len(y["candidates"]),
            "all_candidate_metrics_histories_and_model_tensors_match": all(comparisons),
            "selection_matches": all(x[k] == y[k] for k in ("parent_validation_accuracy", "parent_validation_loss", "best_candidate", "selected", "improved")),
            "final_model_tensors_match": equal_tensors(full / "checkpoints/final_deepened_parent.pth", resumed / "checkpoints/final_deepened_parent.pth")}


if __name__ == "__main__":
    result = {"mode_pause_during_initial": mode_comparison("resume_check_mode_paused_initial"),
              "mode_pause_during_generation": mode_comparison("resume_check_mode_paused"),
              "deepening": deep_comparison(),
              "scope": "Small candidate-boundary checks on one machine; excludes wall time and file paths. No test-set model evaluation."}
    output = ROOT / "resume_comparison_20261121.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if any(not value for section in result.values() if isinstance(section, dict) for value in section.values()):
        raise SystemExit("Resume comparison failed")
