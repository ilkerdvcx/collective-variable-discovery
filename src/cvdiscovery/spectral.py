"""SGOOP conventions from the archived sgoop.py, credited to Z. Smith,
P. Tiwary (algorithm) and P. Bravo Collado (contributor). See README.
"""

from dataclasses import dataclass

import numpy as np

from .data import array, frame_weights


@dataclass(frozen=True)
class Settings:
    bins: int = 20
    wells: int = 2
    neighbors: int = 1

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.bins, self.wells, self.neighbors)
            )
            or self.neighbors >= self.bins
        ):
            raise ValueError("Positive integers required with neighbors < bins")


@dataclass(frozen=True)
class Spectrum:
    gap: float
    probability: np.ndarray
    generator: np.ndarray
    eigenvalues: np.ndarray
    direction: np.ndarray


def histogram(projection, bins, weights=None):
    x = array(projection, 1)
    counts, edges = np.histogram(x, bins, weights=frame_weights(weights, len(x)))
    return counts / counts.sum(), np.digitize(x, edges[:-1]) - 1


class EmptyBinError(ValueError):
    """A trial projection lacks support in at least one bin."""


def generator(p, states, neighbors):
    """Construct the positive-diagonal, zero-column-sum MaxCal matrix."""
    p = array(p, 1)
    states = array(states, 1)
    if not np.isclose(p.sum(), 1) or np.any(p < 0):
        raise ValueError("Expected normalized, nonnegative probabilities")
    if np.any(p == 0):
        raise EmptyBinError(
            "All bins must have positive mass. Review sampling or bin count."
        )
    if not 1 <= neighbors < len(p) or np.any(
        (states < 0) | (states >= len(p)) | (states % 1 != 0)
    ):
        raise ValueError("Invalid neighbor range or bin labels")
    # Preserve self transitions and the original N-frame denominator.
    mean = np.sum(np.abs(np.diff(states)) <= neighbors) / len(states)
    offsets = range(1, neighbors + 1)
    denominator = sum(2 * np.sqrt(p[:-k] * p[k:]).sum() for k in offsets)
    mu = mean / denominator
    matrix = np.zeros((len(p), len(p)))
    for k in offsets:
        i = np.arange(len(p) - k)
        j = i + k
        matrix[i, j] = -mu * np.sqrt(p[i] / p[j])
        matrix[j, i] = -mu * np.sqrt(p[j] / p[i])
    np.fill_diagonal(matrix, -matrix.sum(axis=0))
    return matrix


def evaluate(samples, coefficients, settings=Settings(), *, weights=None, bias=None):
    """Evaluate a first-coefficient-fixed direction without mutating caller data."""
    x = array(samples, 2)
    rc = array(coefficients, 1).copy()
    if len(rc) != x.shape[1] or len(x) < 2:
        raise ValueError("Need multiple frames and one coefficient per column")
    rc[0] = 1
    return _spectrum(x, rc, settings, weights, bias)


def _spectrum(x, rc, settings, weights, bias):
    """Score an explicit nonzero direction on validated samples."""
    rc /= np.sqrt(sum(v**2 for v in rc))
    w = frame_weights(weights, len(x))
    if bias is not None:
        directions = array(np.atleast_2d(bias), 2)
        factors = []
        for direction in directions:
            mass, labels = histogram(x @ direction, settings.bins, w)
            factors.append(mass[labels])
        product = np.prod(factors, axis=0)
        if np.any(product <= 0):
            raise ValueError("Undefined inverse bias weight")
        w = (1 / product) if w is None else w * (1 / product)
    p, labels = histogram(x @ rc, settings.bins, w)
    matrix = generator(p, labels, settings.neighbors)
    values = np.real_if_close(np.sort(np.linalg.eig(matrix)[0]))
    if np.iscomplexobj(values):
        raise ArithmeticError("Unexpected complex spectrum")
    decay = np.exp(-values[values > -1e-10])
    gaps = -np.diff(decay[decay > 0])
    gap = gaps[settings.wells - 1] if settings.wells <= len(gaps) else 0.0
    return Spectrum(float(gap), p, matrix, values, rc)
