"""In-memory cache scoped to one fixed-seed search and training configuration."""
import copy

import numpy as np


class EvaluationCache:
    def __init__(self):
        self._records = {}

    @staticmethod
    def key(genome):
        mask = np.asarray(genome)
        if mask.ndim != 1 or np.any((mask != 0) & (mask != 1)):
            raise ValueError("Cache requires a one-dimensional binary genome")
        return np.asarray(mask, dtype=np.uint8).tobytes()

    def remember(self, genome, record):
        self._records.setdefault(self.key(genome), copy.deepcopy(record))

    def alias(self, genome, name, parent_name):
        record = self._records.get(self.key(genome))
        if record is None:
            return None
        alias = copy.deepcopy(record)
        alias.update({"name": name, "parent_name": parent_name, "cached_from": record["name"]})
        return alias
