# Methods and API

All modules are under `cvdiscovery`. Arrays use frames as rows. Numerical routines convert inputs to float64. The default uses the input scales.

## Descriptors and sampling

- `descriptors.geometry(traj, group1, group2[, group3])` takes zero-based atom index lists. Two mass centers give distance in nm. Three give the angle in radians at the second center. Coordinates are used as supplied, without minimum-image correction. Reconstruct whole molecules first.
- `descriptors.restart_geometry(prod_directory, topology_path, [0], [1], chunk=1000)` streams one descriptor from numbered mmvt.restartN.dcd files. Empty files, duplicate indices and internal numbering gaps raise errors. Verify first and last segments, time step, frame overlap and atom order separately.
- `descriptors.information_distance(x, y, bins=20, bandwidth=0.1)` fits a Gaussian KDE by default, evaluates a rectangular grid over the sampled ranges and normalizes grid mass. Distance is max(0, 1 − I(X,Y)/H(X,Y)). Choose bandwidth in feature units. Optional weights are per frame.
- `data.project(descriptors, coefficients)` pairs mappings by name and returns the unnormalized matrix-vector product. `data.free_energy(samples, bins, weights=None)` returns masked −ln P and bin edges in each dimension. Energies are in kBT units with no offset or bin-volume correction. Empty bins are masked.
- `kinetics.persistence(labels)` returns label and duration in frames. `commitment(visits, minimum)` filters noise labels (−1) and short visits. `count_path(visits, path)` counts overlapping label sequences. `landscape(p)` returns the historical well count and barrier indices for strict excursions above one thermal unit.

## Spectrum

`spectral.evaluate(X, coefficients, Settings(bins=20, wells=2, neighbors=1), weights=None, bias=None)` returns the direction, normalized mass p, positive-diagonal matrix S, sorted eigenvalues and dimensionless gap. The direction is proportional to (1, c₂, …). Optional nonnegative frame weights affect histogram masses. Each bias row is a prior direction. Divide each frame weight by the product of its occupied marginal bin probabilities along those directions. This is the archived heuristic, with no claim of general thermodynamic reweighting.

For N frames with bin labels b and neighbor range d, the archived activity is

    A = sum_t 1[|b(t+1) − b(t)| ≤ d] / N
    μ = A / (2 sum_{k=1..d} sum_i sqrt(p_i p_{i+k}))
    S_ij = −μ sqrt(p_i / p_j)     for 0 < |i−j| ≤ d

All other off-diagonal entries vanish. Set the diagonal to make columns sum to zero. The physical sign convention for a continuous-time generator would use −S. The activity includes unchanged bins and uses N even though there are N−1 adjacent pairs. Frame weights do not enter that count.

Sort eigenvalues in ascending order, retain λ > −1e−10 and positive exp(−λ). For w expected wells take decay factor w minus factor w+1 (one-based). Missing gaps return zero. Specify fewer wells than bins for a meaningful score. No time conversion is implied.

## Search

`optimize.optimize(X, settings, seed=17)` runs a pilot at T=0.01 for 49 hops (50 with bias), then three 200-hop replicas by default. Initial components are step/10 with step=1. Local minimizers have maxiter=10. Set replicas, hops and step explicitly for different budgets. Default production T=0 preserves the disabled calibration callback's effect. Opt in with calibrate=True to use mean absolute successive pilot score differences. T is an optimizer parameter.

Search returns the best gap, coefficients divided by their signed largest-magnitude component, unbiased histogram well count, temperature and production minimization failure count. Divide coefficients by their first element before passing them back to evaluate. Inspect failures and repeat across seeds. A zero failure count only reports SciPy status. Histogram objectives have plateaus where finite-difference gradients can vanish.

For two descriptors, `scan_angles(X, directions=180)` evaluates an evenly spaced grid from 0° up to but excluding 180°. It includes the vertical axis on even grids and resolves exact ties in favor of the first valid angle. It returns the same result fields with temperature and minimizer failures set to zero. A vertical direction cannot be represented by the first-coefficient-fixed evaluate API. Use the returned gap directly.

Both searches report rejected evaluations, including repeated and pilot calls in basin hopping. Direct evaluation raises EmptyBinError for zero bin mass. A trial with that exception receives loss +1 in basin hopping (valid loss is −gap) or is skipped on the grid. Calibration excludes invalid scores. Fewer than two valid pilot scores give T=0. No valid production solution raises EmptyBinError. Other input errors propagate.

With standardize=True, both searches center each descriptor and divide by its unweighted population standard deviation. Constant columns raise an error. Prior bias directions are specified in input units. Search coefficients are mapped back by dividing by the column scales and normalized by the signed largest component. A raw projection differs from its standardized counterpart by an offset and scale. Fit on training data only and reuse the returned raw coefficients on independent samples. Standardizing changes the search grid and can change the selected solution.

## Short visits

The default commitment filter treats visits independently. With max_gap=1, a single one-frame interruption between longer visits to the same nonnegative state is bridged before filtering. Both flanks must exceed max_gap. The interrupted frame is excluded from the duration. Thus 4 A, 1 B, 4 A gives 8 A at minimum=5. This opt-in convention changes path statistics and should be reported.
