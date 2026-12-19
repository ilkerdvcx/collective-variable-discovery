"""Seeded SciPy basin hopping with the CVE_dev.py replica schedule."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import basinhopping

from .data import array
from .kinetics import landscape
from .spectral import Settings, evaluate, histogram


@dataclass(frozen=True)
class Search:
    coefficients: np.ndarray
    gap: float
    wells: int
    temperature: float
    failures: int


DEFAULT_SETTINGS = Settings()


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
):
    """Maximize the spectral gap, returning signed pivot-scaled coefficients."""
    x = array(samples, 2)
    if not np.isfinite(step) or step <= 0 or replicas < 1 or hops < 0 or seed is None:
        raise ValueError(
            "Require seed, positive step and replicas, and nonnegative hops"
        )
    rng = np.random.default_rng(seed)

    def objective(v):
        return -evaluate(x, v, settings, weights=weights, bias=bias).gap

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
    run(49 if bias is None else 50, 0.01, lambda x, f, accepted: history.append(-f))
    temperature = float(np.mean(np.abs(np.diff(history)))) if calibrate else 0.0
    runs = [run(hops, temperature) for _ in range(replicas)]
    best = min(runs, key=lambda r: r.fun)
    # The objective always fixes coordinate zero, even if SciPy perturbs it.
    v = best.x.copy()
    v[0] = 1
    v /= v[np.argmax(np.abs(v))]
    p, _ = histogram(x @ v, settings.bins, weights)
    return Search(
        v,
        float(-best.fun),
        landscape(p)[0],
        temperature,
        sum(r.minimization_failures for r in runs),
    )
