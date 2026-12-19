"""Deterministic software demonstration using arbitrary synthetic features."""

import numpy as np

from cvdiscovery.optimize import optimize
from cvdiscovery.spectral import Settings, evaluate


def main():
    x = np.random.default_rng(42).uniform(size=(1000, 2))
    config = Settings(bins=8, wells=2)
    search = optimize(x, config, seed=17, replicas=2, hops=10)
    result = evaluate(x, search.coefficients / search.coefficients[0], config)
    print("Synthetic gap:", result.gap)
    print("Direction:", result.direction)
    print("Local minimization failures:", search.failures)


if __name__ == "__main__":
    main()
