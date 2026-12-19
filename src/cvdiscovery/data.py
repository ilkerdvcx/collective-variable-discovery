"""Validate trajectory arrays and load numbered MMVT segments."""

import re
from pathlib import Path

import numpy as np


def array(values, rank):
    """Require nonempty, finite float64 data of the indicated rank."""
    x = np.asarray(values, dtype=float)
    if x.ndim != rank or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected finite, nonempty {rank}D data")
    return x


def project(descriptors, coefficients):
    """Apply coefficients by descriptor name, preserving input column order."""
    if not descriptors or descriptors.keys() != coefficients.keys():
        raise ValueError("Descriptor names must match coefficient names exactly")
    matrix = np.column_stack([array(v, 1) for v in descriptors.values()])
    return matrix @ array([coefficients[k] for k in descriptors], 1)


def restart_files(directory):
    """Return contiguous numbered segments, rejecting empty and duplicate restarts."""
    files = {}
    for path in Path(directory).glob("mmvt.restart*.dcd"):
        match = re.fullmatch(r"mmvt\.restart(\d+)\.dcd", path.name)
        if not match or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Invalid or empty segment: {path}")
        index = int(match[1])
        if index in files:
            raise ValueError(f"Duplicate restart {index}")
        files[index] = path
    if not files or max(files) - min(files) + 1 != len(files):
        raise ValueError("Missing restart segments")
    return [files[i] for i in sorted(files)]


def frame_weights(weights, size):
    if weights is None:
        return None
    w = array(weights, 1)
    if len(w) != size or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("Expected nonnegative frame weights with positive finite sum")
    return w


def free_energy(samples, bins, weights=None):
    """Return masked -ln(bin mass) in kBT and edges for each coordinate."""
    x = array(samples, 2)
    counts, edges = np.histogramdd(x, bins=bins, weights=frame_weights(weights, len(x)))
    if counts.sum() <= 0:
        raise ValueError("No positive mass within histogram")
    return -np.ma.log(counts / counts.sum()), edges
