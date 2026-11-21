"""MODE operators for minimising validation error and measured FLOPs."""
import numpy as np

from algorithms.structured_pruning import repair_genome


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def nondominated_fronts(population):
    remaining = list(range(len(population)))
    fronts = []
    while remaining:
        front = [i for i in remaining if not any(
            dominates(population[j]["objectives"], population[i]["objectives"])
            for j in remaining if j != i
        )]
        fronts.append(front)
        front_set = set(front)
        remaining = [i for i in remaining if i not in front_set]
    return fronts


def crowding(population, front):
    distances = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: float("inf") for index in front}
    for objective in (0, 1):
        order = sorted(front, key=lambda i: population[i]["objectives"][objective])
        low = population[order[0]]["objectives"][objective]
        high = population[order[-1]]["objectives"][objective]
        if high == low:
            continue
        distances[order[0]] = distances[order[-1]] = float("inf")
        for pos in range(1, len(order) - 1):
            distances[order[pos]] += (population[order[pos + 1]]["objectives"][objective] - population[order[pos - 1]]["objectives"][objective]) / (high - low)
    return distances


def select(population, size):
    selected = []
    for front in nondominated_fronts(population):
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            distance = crowding(population, front)
            selected.extend(sorted(front, key=lambda i: distance[i], reverse=True)[:size-len(selected)])
            break
    return [population[i] for i in selected]


def select_parent_offspring(parents, children, prefer_unique=False):
    """Pairwise dominance; optional exploratory preference for unique genomes."""
    if not parents or len(parents) != len(children):
        raise ValueError("Parents and children must have equal nonzero size")
    pool = []
    for parent, child in zip(parents, children):
        if dominates(parent["objectives"], child["objectives"]):
            pool.append(parent)
        elif dominates(child["objectives"], parent["objectives"]):
            pool.append(child)
        else:
            pool.extend((parent, child))
    if not prefer_unique:
        return select(pool, len(parents)) if len(pool) > len(parents) else pool
    # Group only after pairwise survival. Within an identical genotype retain
    # the lexicographically best objective pair, keeping the first exact tie.
    representatives = {}
    duplicate_candidates = []
    for item in pool:
        key = tuple(item["genome"])
        if key not in representatives:
            representatives[key] = item
        elif tuple(item["objectives"]) < tuple(representatives[key]["objectives"]):
            duplicate_candidates.append(representatives[key])
            representatives[key] = item
        else:
            duplicate_candidates.append(item)
    unique = list(representatives.values())
    if len(unique) >= len(parents):
        return select(unique, len(parents))
    # The pairwise survivor pool may not contain enough distinct genotypes.
    # Fill the remaining slots from its duplicates rather than inventing masks.
    return unique + select(duplicate_candidates, len(parents) - len(unique))


def offspring(population, index, generation, generations, f0, cr, rng, sizes,
              binarization="floor_clip", rounding_rng=None):
    """DE/current/1 with floor/clip or exploratory stochastic binarization."""
    choices = [i for i in range(len(population)) if i != index]
    r1, r2 = rng.choice(choices, size=2, replace=False)
    x = population[index]["genome"].astype(float)
    mutant = x + f0 * (1 - generation / generations) * (
        population[r1]["genome"].astype(float) - population[r2]["genome"].astype(float)
    )
    use_mutant = rng.random(len(x)) <= cr
    use_mutant[rng.integers(len(x))] = True
    raw = np.where(use_mutant, mutant, x)
    if binarization == "floor_clip":
        trial = np.clip(np.floor(raw), 0, 1).astype(np.uint8)
    elif binarization == "stochastic_clip":
        if rounding_rng is None:
            raise ValueError("A separate rounding RNG is required for stochastic binarization")
        trial = (rounding_rng.random(len(raw)) < np.clip(raw, 0, 1)).astype(np.uint8)
    else:
        raise ValueError(f"Unknown binarization method: {binarization}")
    return repair_genome(trial, sizes)


def choose_knee(population, preference=(1, 2)):
    front = nondominated_fronts(population)[0]
    values = np.asarray([population[i]["objectives"] for i in front], dtype=float)
    span = np.ptp(values, axis=0)
    normalized = np.divide(values - values.min(axis=0), span, out=np.zeros_like(values), where=span != 0)
    weights = np.asarray([3 - p for p in preference], dtype=float)
    if np.any(weights <= 0):
        raise ValueError("Preference entries must be 1 or 2")
    scores = normalized @ (weights / weights.sum())
    return front[int(np.argmin(scores))]
