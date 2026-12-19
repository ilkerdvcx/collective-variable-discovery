"""Synthetic two-state observations for tutorials. All quantities are dimensionless."""

import numpy as np

MEAN = np.array([1.0, 0.65])
WIDTH = 0.54


def trajectory(seed=42, frames=60000, switch=0.02):
    """Draw a stationary symmetric Markov chain with isotropic Gaussian emissions."""
    if type(frames) is not int or frames < 2 or not 0 <= switch <= 1:
        raise ValueError("Use at least two frames and a switch probability in [0, 1]")
    rng = np.random.default_rng(seed)
    flips = rng.random(frames) < switch
    flips[0] = rng.random() < 0.5
    states = np.cumprod(np.where(flips, -1, 1))
    return states[:, None] * MEAN + rng.normal(scale=WIDTH, size=(frames, 2))


def projected_mass(edges, slope):
    """Exact mixture probabilities conditional on falling inside the bin range."""
    from scipy.special import ndtr

    edges = np.asarray(edges, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.diff(edges) > 0)
        or not np.isfinite(slope)
    ):
        raise ValueError("Use increasing edges and a finite slope")
    shift = MEAN @ [1, slope] / np.hypot(1, slope)
    cdf = (ndtr((edges - shift) / WIDTH) + ndtr((edges + shift) / WIDTH)) / 2
    if cdf[-1] <= cdf[0]:
        raise ValueError("No resolvable probability in bin range")
    return np.diff(cdf) / (cdf[-1] - cdf[0])
