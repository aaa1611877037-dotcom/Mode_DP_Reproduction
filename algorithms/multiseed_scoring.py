"""Fixed-epoch candidate scoring across independently seeded fine-tunes."""
import math
import statistics


def summarize_seed_scores(runs):
    """Return mean objective and a reproducible representative checkpoint.

    The representative is closest to the mean validation accuracy; ties use
    the smaller seed. Its score is not the multi-seed mean. This choice does
    not constitute test-set evaluation or an ensemble.
    """
    if not runs or len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("Runs must be nonempty with unique seeds")
    if len({r["flops"] for r in runs}) != 1:
        raise ValueError("FLOPs must match across training seeds")
    values = [r["validation_accuracy"] for r in runs]
    losses = [r["validation_loss"] for r in runs]
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values) or any(not math.isfinite(x) for x in losses):
        raise ValueError("Validation scores must be finite and accuracies in [0,1]")
    mean = statistics.mean(values)
    representative = min(runs, key=lambda r: (abs(r["validation_accuracy"] - mean), r["seed"]))
    return {"validation_accuracy": mean,
            "validation_accuracy_sample_std": statistics.stdev(values) if len(values) > 1 else None,
            "validation_loss": statistics.mean(losses), "flops": runs[0]["flops"],
            "representative_seed": representative["seed"],
            "representative_validation_accuracy": representative["validation_accuracy"],
            "checkpoint": representative["checkpoint"]}
