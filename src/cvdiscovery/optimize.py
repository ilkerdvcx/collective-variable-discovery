"""Seeded SciPy basin hopping with the CVE_dev.py replica schedule."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import basinhopping

from .data import array
from .kinetics import landscape
from .spectral import EmptyBinError, Settings, _spectrum, evaluate, histogram


@dataclass(frozen=True)
class Search:
    coefficients: np.ndarray
    gap: float
    wells: int
    temperature: float
    failures: int
    rejected: int = 0


DEFAULT_SETTINGS = Settings()


def _prepare(samples, standardize, bias):
    x = array(samples, 2)
    scale = np.ones(x.shape[1])
    if standardize:
        scale = x.std(axis=0)
        if np.any(scale == 0):
            raise ValueError("Cannot standardize constant descriptors")
        x = (x - x.mean(axis=0)) / scale
        if bias is not None:
            directions = array(np.atleast_2d(bias), 2)
            if directions.shape[1] != len(scale):
                raise ValueError("Expected one bias coefficient per column")
            bias = directions * scale
    return x, scale, bias


def _result(x, scale, v, gap, settings, weights, temperature, failures, rejected):
    v = v / v[np.argmax(np.abs(v))]
    p, _ = histogram(x @ v, settings.bins, weights)
    raw = v / scale
    raw /= raw[np.argmax(np.abs(raw))]
    return Search(raw, float(gap), landscape(p)[0], temperature, failures, rejected)


def scan_angles(
    samples,
    settings=DEFAULT_SETTINGS,
    *,
    directions=180,
    standardize=False,
    weights=None,
    bias=None,
):
    """Score a half-circle of 2D directions, including both axes for even grids."""
    x, scale, bias = _prepare(samples, standardize, bias)
    if x.shape[1] != 2 or type(directions) is not int or directions < 2:
        raise ValueError("Need two descriptors and at least two directions")
    rejected = 0
    best = None
    for i in range(directions):
        theta = np.pi * i / directions
        v = (
            np.array([0.0, 1.0])
            if 2 * i == directions
            else np.array([np.cos(theta), np.sin(theta)])
        )
        try:
            result = _spectrum(x, v, settings, weights, bias)
        except EmptyBinError:
            rejected += 1
            continue
        if best is None or result.gap > best.gap:
            best = result
    if best is None:
        raise EmptyBinError("No valid direction. Review sampling or reduce bins.")
    return _result(
        x, scale, best.direction, best.gap, settings, weights, 0.0, 0, rejected
    )


def optimize(
    samples,
    settings=DEFAULT_SETTINGS,
    *,
    seed,
    step=1.0,
    replicas=3,
    hops=200,
    calibrate=False,
    weights=None,
    bias=None,
    standardize=False,
):
    """Maximize the spectral gap, returning signed pivot-scaled coefficients."""
    x, scale, bias = _prepare(samples, standardize, bias)
    if not np.isfinite(step) or step <= 0 or replicas < 1 or hops < 0 or seed is None:
        raise ValueError(
            "Require seed, positive step and replicas, and nonnegative hops"
        )
    rng = np.random.default_rng(seed)

    rejected = 0

    def objective(v):
        nonlocal rejected
        try:
            return -evaluate(x, v, settings, weights=weights, bias=bias).gap
        except EmptyBinError:
            # Valid losses are nonpositive. Keep finite differences finite.
            rejected += 1
            return 1.0

    def run(n, temp, callback=None):
        return basinhopping(
            objective,
            np.full(x.shape[1], step / 10),
            niter=n,
            T=temp,
            stepsize=step,
            rng=rng,
            callback=callback,
            minimizer_kwargs={"options": {"maxiter": 10}},
        )

    history = []
    run(
        49 if bias is None else 50,
        0.01,
        lambda x, f, accepted: history.append(-f) if f <= 0 else None,
    )
    temperature = (
        float(np.mean(np.abs(np.diff(history))))
        if calibrate and len(history) > 1
        else 0.0
    )
    runs = [run(hops, temperature) for _ in range(replicas)]
    best = min(runs, key=lambda r: r.fun)
    # The objective always fixes coordinate zero, even if SciPy perturbs it.
    v = best.x.copy()
    v[0] = 1
    if best.fun > 0:
        raise EmptyBinError(
            "No valid production direction. Review sampling or reduce bins."
        )
    return _result(
        x,
        scale,
        v,
        -best.fun,
        settings,
        weights,
        temperature,
        sum(r.minimization_failures for r in runs),
        rejected,
    )
