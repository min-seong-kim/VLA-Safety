"""Fixed temporal sampling for normal policy fitting; held-out reference episodes stay dense."""

import numpy as np

from v8_experiment import key_seed

FIT_WINDOWS = 12


def select_starts(num_actions, task, trial, bank):
    if bank == "teacher_ref":
        return np.arange(0, num_actions, 5, dtype=np.int32)
    grid = np.arange(0, num_actions - 9, 5, dtype=np.int32)
    if bank != "policy_fit" or len(grid) <= FIT_WINDOWS:
        return grid
    interior = np.array_split(grid[1:-1], FIT_WINDOWS - 2)
    rng = np.random.default_rng(key_seed("fit_windows", task, trial))
    middle = [section[rng.integers(len(section))] for section in interior]
    return np.asarray([grid[0], *middle, grid[-1]], dtype=np.int32)
