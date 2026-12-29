# Evidence and limits

The reference was the root source snapshot, including CVE_dev.py, CVE_analysis_tools_dev.py, kinetics.py, sgoop.py and amino_fast.py. Dated variants were retained separately. The snapshot that generated historical figures remains unknown.

## What was checked

The repository tests include an analytical two-bin spectrum, column sums, stationarity, detailed balance, input immutability, a synthetic legacy score, masked energy, state sequences, seeded repeatability, descriptor geometry, DCD round trips, KDE symmetry and plotting.

A separate private comparison harness extracted selected definitions from the original modules. Four NumPy seeds (0–3) generated 500 × 2 uniform features with optional weights and one optional bias direction. For 20 bins, two wells and nearest neighbors, histogram masses, spectra and gaps agreed within 1e−12 absolute tolerance with up to 1e−12 relative tolerance for arrays. The harness also compared projections, geometry, KDE distance, free energy, state persistence, commitment, paths, wells and barriers. NumPy 2 required aliasing the removed np.product to np.prod in the reference process. The original files and harness are excluded from distribution.

## Changes that matter for interpretation

- Inputs are copied before fixing coefficient zero. The legacy objective mutated optimizer arrays. Returned coefficients now represent the evaluated direction. Seeded search paths and optima may differ from historical runs.
- Direct evaluation rejects empty spectral bins. Searches count and skip these trials. The legacy masked division behavior is undefined for this use. Bias histograms use the requested bin count instead of an internal default of 20. Other resolutions lack historical parity evidence.
- Distances and angles use vectorized arithmetic. Angle cosines are clipped for rounding and coincident centers fail. KDE log densities are shifted before exponentiation. Named weights avoid sorting labels independently.
- File ordering is numerical and all frames are retained. Empty restarts require investigation. No missing data were imputed.

## Unverified

No physical validation, historical simulation reproduction or speed measurement has been performed. The synthetic tests cannot establish appropriate descriptors, converged populations, correct anchor weights or reliable rates. The ASOP simulation loop, HIDR preparation, OpenMM execution, distributed AMINO selection, multidimensional state graphs and system-specific drivers remain outside this package. Their dependency versions, data provenance and integration behavior require separate review.

Before releasing additional research components, confirm institutional and collaborator permission, rights to local adaptations and the appropriate license. Review every commit and the final archive again. Keep private trajectories, serialized calculations, original Git history and unpublished results outside this repository.

## Synthetic projection checks

The tutorial model emits observations from equally weighted Gaussians centered at ±(1, 0.65) with isotropic standard deviation 0.54. For a unit direction u the projected means are ±u·(1, 0.65) with unchanged standard deviation. The analytic reference integrates both Gaussian CDFs over each bin and conditions on the plotted range.

```mermaid
flowchart TD
    A[Known two-state model] --> B[Seed 42]
    A --> C[Seed 91]
    B --> D[Scan slopes at fixed bin count]
    D --> E[Choose maximum on first sample]
    E --> F[Compare at selected slope]
    C --> F
    F --> G[Repeat across bin counts]
```

The tests check an orthogonal projection with zero mean in both states, deterministic sampling and an independent-emission histogram against analytic mass. Tutorial execution checks that fresh kernels produce plots and widgets. It does not establish physical kinetics or convergence on molecular data.

## Direction regression

For the default two-state trajectory the emission axis is arctan(0.65) = 33.02°. A one-degree scan of [0°, 180°) with 20 bins rejected 24 of 180 directions and selected 34° modulo 180°. The test accepts a 3° deviation on this fixed sample. With 6 bins the peak moved to 27°. The geometric reference is not a theorem about the SGOOP optimum. Unit conversion is checked separately with a standardized, biased scan.
