"""Discrete state analysis adapted from the SGOOP tutorial kinetics.py."""

import numpy as np

from .data import array


def persistence(labels):
    """Run-length encode a sequence as (state, frame count) rows."""
    x = array(labels, 1)
    boundaries = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
    return np.column_stack((x[boundaries[:-1]], np.diff(boundaries)))


def commitment(states, minimum, *, max_gap=0):
    """Retain visits to nonnegative labels lasting at least minimum frames."""
    visits = array(states, 2)
    if visits.shape[1] != 2 or not np.isfinite(minimum) or minimum < 0:
        raise ValueError("Expected two columns and a nonnegative duration")
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative frame count")
    if max_gap:
        if np.any(visits[:, 1] <= 0) or np.any(visits[:, 1] % 1):
            raise ValueError("Expected positive integer frame counts")
        # Bridge a single short excursion only when both flanks are longer.
        # Count observed frames in the state, excluding the interruption.
        merged = []
        for label, duration in visits:
            if (
                len(merged) >= 2
                and merged[-2][0] == label
                and label >= 0
                and merged[-1][1] <= max_gap
                and min(merged[-2][1], duration) > max_gap
            ):
                merged.pop()
                merged[-1][1] += duration
            else:
                merged.append([label, duration])
        visits = np.asarray(merged)
    return visits[(visits[:, 0] > -1) & (visits[:, 1] >= minimum)]


def count_path(states, path):
    """Count overlapping occurrences among visit labels."""
    visits = array(states, 2)
    target = array(path, 1)
    if visits.shape[1] != 2:
        raise ValueError("Expected label and duration columns")
    if len(target) > len(visits):
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(visits[:, 0], len(target))
    return int(np.count_nonzero((windows == target).all(axis=1)))


def landscape(probability):
    """Return legacy well count and barrier indices using the strict 1 kBT rule."""
    p = array(probability, 1)
    if np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("Expected normalized probabilities")
    high = low = peak = np.inf
    peak_index = 0
    rising = True
    barriers = []
    for index, mass in enumerate(p):
        energy = -np.log(mass) if mass else np.inf
        if energy > high:
            high = energy
            if high > peak:
                peak_index, peak = index, high
            if high - low > 1:
                low = energy
                rising = True
        elif energy < low:
            low = energy
            if high - low > 1:
                if rising:
                    barriers.append(peak_index)
                    peak_index, peak = index, 0
                high = energy
                rising = False
    return len(barriers), barriers[1:]
