# Collective variable discovery

[![Scientific Python tests](https://github.com/ilkerdvcx/collective-variable-discovery/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ilkerdvcx/collective-variable-discovery/actions/workflows/tests.yml)
![Python 3.12 tested](docs/figures/python.svg)
[![Synthetic examples](docs/figures/data.svg)](examples/landscape.py)
[![JupyterLab tutorials](docs/figures/lab.svg)](notebooks)

**Can one reaction coordinate distinguish two molecular states?** `cvdiscovery` scores linear combinations of time-ordered molecular descriptors using spectral gap optimization of order parameters (SGOOP). Use it to calculate distances and angles, compare candidate projections and inspect where sampling limits your conclusions.

[Quick start](#run-a-reproducible-example) · [Methods](docs/methods.md) · [Tests and limitations](docs/validation.md) · [Attribution](#provenance)

![Two synthetic basins and the projected free energy profile compared with the exact Gaussian mixture](docs/figures/landscape.png)

**A known reference.** A hidden sign switches with probability 0.02 per frame. The plot uses 60,000 synthetic observations with Gaussian noise. White cells had no observations. The color scale saturates above 5 kBT. The right panel compares sampled bin masses with the exact mixture projected along the dashed line. Each −ln P curve is shifted to a minimum of zero. [Regenerate the figure](examples/landscape.py).

## Explore the tutorials

| Notebook | Try this |
| --- | --- |
| [01 · Free energy landscape](notebooks/01_landscape.ipynb) | Rotate the projection until two distinct populations overlap. Change the resolution to examine the tails. |
| [02 · Spectral gap sensitivity](notebooks/02_projection.ipynb) | Select a direction on one trajectory and inspect its score on an independent sample. |

GitHub shows the source. Run the notebooks in JupyterLab for sliders and live plots. Clear cell outputs before committing. Both notebooks use only generated observations.

```mermaid
flowchart LR
    A[MDTraj frames] --> B[Mass centers and angles]
    B --> C[Ordered descriptors]
    D[Synthetic model] --> C
    C --> E[Linear projection]
    E --> F[Free energy]
    E --> G[MaxCal spectrum]
    G --> H[Spectral gap]
    H --> I[Basin hopping]
    I --> E
```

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

For interactive tutorials, continue in the same environment.

```sh
python -m pip install -c constraints.txt '.[tutorials]'
python examples/landscape.py
python examples/check_notebooks.py
python -m jupyter lab notebooks/
```

For numerical analysis alone install with `python -m pip install .`. The optional groups add MDTraj, scikit-learn, Matplotlib and pytest. Tests for absent extras skip. The constraints pin the tested direct dependencies. The original test environment without the tutorial tools is in [environment.txt](environment.txt).

The example scans 180 directions in a synthetic two-state trajectory. With seed 42 and 20 bins, the highest valid gap occurs at 34°. The axis joining the emission centers lies at 33.02°. The agreement is a regression check for this model. The two angles can differ with sampling and bin count.

```python
from cvdiscovery.optimize import scan_angles
from cvdiscovery.toy import trajectory

result = scan_angles(trajectory(seed=42))
print(result.coefficients, result.gap, result.rejected)
```

For descriptors in different units, try `standardize=True` and compare sensitivity. The returned coefficients apply to the original columns. See [search conventions](docs/methods.md#search) before interpreting the score.

## Scientific workflow

1. Compute descriptors on consistent, chronologically ordered frames. Document imaging, alignment, sampling interval and feature units. Pairwise AMINO distances can identify potentially redundant observables.
2. Choose a candidate direction. Normalize the direction, project the frames and estimate bin probabilities.
3. Construct a Maximum Caliber matrix and score the separation between slow and fast modes. Compare directions using the same sampling and binning conventions.
4. Scan angles for two descriptors or use seeded SciPy basin hopping for larger sets. Check convergence, sensitivity to binning and stability on independent trajectories before assigning mechanistic meaning.

A useful reaction coordinate can inform enhanced sampling or milestone placement. The MDTraj adapter reads numbered DCD restarts from a single SEEKR2 MMVT anchor. Pooling independently confined anchors can introduce artificial transitions and requires a separately justified weighting and kinetic model. This package does not launch SEEKR2 or estimate binding rates.

See [Methods and API](docs/methods.md) and [Evidence and limits](docs/validation.md).

## Provenance

The recovered CVE workflow connects trajectory processing, spectral optimization and simulation analysis. The maintainer confirmed authorization to publish this version. See the licensing notes below for reuse terms. This refactor separates those functions and adds explicit inputs, guards, seeded searches and tests.

- [Tiwary and Berne, PNAS (2016)](https://doi.org/10.1073/pnas.1600917113) describe SGOOP. The archived sgoop.py credits Zachary Smith as author, Pratyush Tiwary for the algorithm and Pablo Bravo Collado as contributor.
- [Ravindra, Smith and Tiwary (2020)](https://doi.org/10.1039/C9ME00115H) describe AMINO. The archived amino_fast.py credits Ravindra and Smith as maintainers. Only its KDE pair distance is adapted here.
- SciPy supplies basin hopping, scikit-learn supplies KDE and MDTraj supplies trajectory IO and centers of mass. SEEKR2 and OpenMM are separate simulation projects.

See the [component licensing and release review](docs/rights.md).
