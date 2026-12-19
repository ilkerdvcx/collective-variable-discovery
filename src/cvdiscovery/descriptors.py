"""Mass-weighted descriptors and the AMINO pairwise distance."""

import numpy as np

from .data import array, frame_weights


def geometry(trajectory, *groups):
    """Compute COM distance (two groups, nm) or angle (three groups, radians)."""
    import mdtraj as md

    if len(groups) not in (2, 3):
        raise ValueError("Supply two or three atom groups")
    centers = []
    for group in groups:
        ids = np.asarray(group)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= trajectory.n_atoms
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Expected distinct valid atom indices within each group")
        centers.append(array(md.compute_center_of_mass(trajectory.atom_slice(ids)), 2))
    a = centers[0] - centers[1]
    lengths = np.linalg.norm(a, axis=1)
    if len(groups) == 2:
        return lengths
    b = centers[2] - centers[1]
    scale = lengths * np.linalg.norm(b, axis=1)
    if np.any(scale == 0):
        raise ValueError("Angle undefined for coincident centers")
    return np.arccos(np.clip((a * b).sum(axis=1) / scale, -1, 1))


def information_distance(x, y, *, bins, bandwidth, kernel="gaussian", weights=None):
    """AMINO KDE distance from amino_fast.py (Ravindra and Smith)."""
    from sklearn.neighbors import KernelDensity

    x, y = array(x, 1), array(y, 1)
    if bins < 2 or len(x) != len(y):
        raise ValueError("Need paired samples and at least two grid points")
    kde = KernelDensity(kernel=kernel, bandwidth=bandwidth)
    kde.fit(np.column_stack((x, y)), sample_weight=frame_weights(weights, len(x)))
    grid = np.meshgrid(*(np.linspace(a.min(), a.max(), bins) for a in (x, y)))
    scores = kde.score_samples(np.column_stack([axis.ravel() for axis in grid]))
    if not np.isfinite(scores.max()):
        raise ValueError("No density on grid")
    mass = np.exp(scores - scores.max()).reshape(bins, bins)
    mass /= mass.sum()
    marginal = np.outer(mass.sum(axis=1), mass.sum(axis=0))
    info = np.sum(mass * np.ma.log(np.ma.divide(mass, marginal)))
    entropy = -np.sum(mass * np.ma.log(mass))
    if entropy <= 0:
        raise ValueError("Undefined distance for zero joint entropy")
    return max(0.0, float(1 - info / entropy))


def restart_geometry(directory, topology, *groups, chunk=1000):
    """Stream numbered DCD files in one anchor and return one value per frame."""
    import mdtraj as md

    from .data import restart_files

    if type(chunk) is not int or chunk < 1:
        raise ValueError("Chunk size must be a positive integer")
    blocks = []
    for segment in restart_files(directory):
        before = len(blocks)
        for trajectory in md.iterload(str(segment), top=str(topology), chunk=chunk):
            blocks.append(geometry(trajectory, *groups))
        if len(blocks) == before:
            raise ValueError(f"No frames in {segment}")
    return np.concatenate(blocks)
