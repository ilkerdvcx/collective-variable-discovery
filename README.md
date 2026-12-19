# Collective variable discovery

How much of a molecular trajectory can a single reaction coordinate retain? This research package scores linear projections of time-ordered descriptors using spectral gap optimization of order parameters (SGOOP). It also computes mass-weighted geometry, pairwise information distances, binned free energies and state visits.

**Private evaluation version.** The examples use synthetic data. See [third-party MIT terms](THIRD_PARTY_NOTICES.md) for upstream components. Rights to research modifications remain under review. No project-wide license has been selected.

## Run a reproducible example

Use Python 3.12 on Linux for the tested configuration. From the repository root run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt '.[test,md,selection,plot]'
python -m pip check
python -m pytest -q
python examples/synthetic.py
```

For numerical analysis alone install with `python -m pip install .`. The optional groups add MDTraj, scikit-learn, Matplotlib and pytest. Tests for absent extras skip. The constraints pin the tested direct dependencies. The full tested environment is in [environment.txt](environment.txt).

The example searches two independent uniform random features with a fixed seed, prints a gap and direction, and reports production minimization failures. Independent draws have no physical interpretation as a molecular trajectory. To inspect a known direction directly:

```python
import numpy as np
from cvdiscovery.spectral import Settings, evaluate
from cvdiscovery.plot import profile

x = np.random.default_rng(8).uniform(size=(1000, 2))
result = evaluate(x, [1., 0.2], Settings(bins=8, wells=2))
print(result.gap, result.direction)
profile(result).savefig("profile.png")
```

## Scientific workflow

1. Compute descriptors on consistent, chronologically ordered frames. Document imaging, alignment, sampling interval and feature units. Pairwise AMINO distances can identify potentially redundant observables.
2. Choose a candidate direction. The implementation fixes its first coefficient to one, normalizes to unit length, projects the frames and estimates bin probabilities.
3. Construct a Maximum Caliber matrix and score the separation between slow and fast modes. Compare directions using the same sampling and binning conventions.
4. Use seeded SciPy basin hopping to explore candidate directions. Check convergence, sensitivity to binning and stability on independent trajectories before assigning mechanistic meaning.

A useful reaction coordinate can inform enhanced sampling or milestone placement. The MDTraj adapter reads numbered DCD restarts from a single SEEKR2 MMVT anchor. Pooling independently confined anchors can introduce artificial transitions and requires a separately justified weighting and kinetic model. This package does not launch SEEKR2 or estimate binding rates.

See [Methods and API](docs/methods.md) and [Evidence and limits](docs/validation.md).

## Provenance

The recovered CVE workflow connects trajectory processing, spectral optimization and simulation analysis. Individual authorship and institutional rights remain to be confirmed. This refactor separates those functions and adds explicit inputs, guards, seeded searches and tests.

- [Tiwary and Berne, PNAS (2016)](https://doi.org/10.1073/pnas.1600917113) describe SGOOP. The archived sgoop.py credits Zachary Smith as author, Pratyush Tiwary for the algorithm and Pablo Bravo Collado as contributor.
- [Ravindra, Smith and Tiwary (2020)](https://doi.org/10.1039/C9ME00115H) describe AMINO. The archived amino_fast.py credits Ravindra and Smith as maintainers. Only its KDE pair distance is adapted here.
- SciPy supplies basin hopping, scikit-learn supplies KDE and MDTraj supplies trajectory IO and centers of mass. SEEKR2 and OpenMM are separate simulation projects.

See the [component licensing and release review](docs/rights.md).
