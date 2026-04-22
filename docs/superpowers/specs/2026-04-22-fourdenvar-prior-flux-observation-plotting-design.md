# FourDEnVar Prior-Flux Semantics And Observation Plotting Design

## Goal

Make the FourDEnVar cycling result chain scientifically unambiguous and plotting-complete for the `center60 s500_b4 priorcov` workflow.

This design has three concrete goals:

1. Save `prior_flux.nc` as the actual assimilation prior that entered the model, after applying `flux_scale`.
2. Generate observation-space products for `true / prior / posterior` simulated concentrations so the result plots can compare all three consistently at `HXW` and `YC`.
3. Generate monthly uncertainty-reduction maps from real prior/posterior uncertainty products when they exist, and skip explicitly when they do not.

## Problem Statement

The current workflow still has three gaps:

1. Result semantics are ambiguous.
   The source prior file and the assimilation prior are not always clearly separated in downstream analysis. For `flux_scale = 0.5`, the assimilation prior should be interpreted as `0.5 * true_flux`, but that meaning is easy to lose if downstream code re-reads the source prior instead of the saved run output.

2. Concentration comparison plots are incomplete.
   The common plotting flow can draw observation-fit plots when `observations.nc`, `prior_observations.nc`, and `post_observations.nc` exist, but the current cycling priorcov result does not automatically produce the `true / prior / posterior` simulation products needed for a direct scientific comparison plot.

3. Uncertainty-reduction plotting is wired but usually skipped.
   The common flux-map plotter already supports `uncertainty_reduction_monthly.png`, but the priorcov/cycling chain does not reliably produce the required `prior_error_sd_monthly_lat_lon.nc` and `post_error_sd_monthly_lat_lon.nc`.

## Scientific Semantics

The result chain must use these definitions consistently:

- `true_flux.nc`: unscaled true flux.
- `prior_flux.nc`: assimilation prior actually used by the inversion, after applying `flux_scale`.
- `post_flux*.nc`: posterior flux from the inversion.

For the current grid3 OSSE configs with `flux_scale = 0.5`, this means:

- source true flux is the unscaled truth,
- assimilation prior is `0.5 * true_flux`,
- posterior is what the inversion estimates starting from that scaled prior.

Downstream analysis and plotting must consume the saved run products in the result directory rather than inferring semantics from the source input files.

## User-Facing Outputs

This design adds two user-facing plot families.

### 1. Concentration Time Series

Generate one figure:

- `plots/00_common/timeseries/concentration_true_prior_post_timeseries.png`

Layout:

- two vertical panels,
- top panel for `HXW`,
- bottom panel for `YC`.

Each panel contains three simulated concentration curves:

- `true`,
- `prior`,
- `posterior`.

These curves must be computed on the same station set, same observation times, and same forward/Jacobian interpretation so they are directly comparable.

### 2. Monthly Uncertainty Reduction Map

Generate one figure:

- `plots/00_common/flux_maps/uncertainty_reduction_monthly.png`

Definition:

- `((prior_sd - post_sd) / prior_sd) * 100`

If the required uncertainty products are missing, plotting must print a clear skip message and continue without failing the whole plotting run.

## Implementation Approach

This work should be implemented in the formal `cycling -> post_process -> plotting` chain rather than as an analysis-only script.

### A. Save Assimilation Prior Explicitly

In `src/fourdenvar/cycling_fourdenvar.py`:

- when saving `prior_flux.nc`, write the prior flux exactly as used by the assimilation,
- ensure `flux_scale` is already applied before that file is written,
- keep `true_flux.nc` unscaled.

This removes downstream ambiguity and makes result products self-describing.

### B. Build Observation-Space Products In Post-Process

In `src/post_process.py`:

- generate `true_observations.nc`,
- generate `prior_observations.nc`,
- generate `post_observations.nc`.

These products should preserve:

- station labels,
- observation times,
- `dat_X`,
- any compatible metadata already used by existing observation plotting.

The post-process stage is the right place for this because it already owns run-result normalization and product derivation.

### C. Build Uncertainty Products In Post-Process

In `src/post_process.py`:

- consume `prior_error_cov_daily.nc` / `prior_error_cov_monthly.nc` when present,
- consume `post_error_cov_daily.nc` / `post_error_cov_monthly.nc` when present,
- generate `prior_error_sd_daily.nc`, `prior_error_sd_monthly.nc`,
- generate `post_error_sd_daily.nc`, `post_error_sd_monthly.nc`,
- map those onto lat/lon as `*_lat_lon.nc`.

If covariance products are genuinely absent for the current cycling workflow, post-process must not fabricate uncertainty products. It should surface that absence clearly so plotting can skip the uncertainty-reduction map honestly.

### D. Extend Common Plotting

In `src/plotting/timeseries.py`:

- add a new plotting function for the `HXW + YC` dual-panel `true / prior / posterior` concentration figure.

In `src/plotting/flux_maps.py`:

- keep using the existing uncertainty-reduction map logic,
- ensure it runs automatically whenever monthly lat/lon uncertainty products exist.

In both cases:

- missing inputs must cause a clear skip message,
- not a hard plotting failure.

## File-Level Scope

Primary files:

- `src/fourdenvar/cycling_fourdenvar.py`
- `src/post_process.py`
- `src/plotting/timeseries.py`
- `src/plotting/flux_maps.py`

Primary tests:

- plotting tests under `src/tests/`
- post-process regression tests under `src/tests/`
- any focused FourDEnVar regression needed to lock `prior_flux` semantics

## Validation Requirements

Implementation is complete only if all of the following are true.

### 1. Prior Semantics Are Verifiable

For a config with `flux_scale = 0.5`:

- `prior_flux.nc` in the run directory must match the actual assimilation prior,
- it must be numerically consistent with the scaled truth expectation,
- downstream analysis must not need to read the source prior file to understand prior semantics.

### 2. Concentration Plot Is Generated

For the real `center60 s500_b4 priorcov` result:

- `concentration_true_prior_post_timeseries.png` is created,
- it contains both `HXW` and `YC`,
- each panel includes `true`, `prior`, and `posterior`.

### 3. Uncertainty Reduction Map Is Generated Or Honestly Skipped

If uncertainty products exist:

- `uncertainty_reduction_monthly.png` is created.

If they do not exist:

- plotting prints an explicit skip reason,
- plotting still completes successfully.

### 4. Tests Cover The New Semantics

At minimum, tests must cover:

- saving scaled prior semantics,
- generating the new concentration time-series plot when observation-space products exist,
- generating the uncertainty-reduction map when monthly uncertainty products exist,
- safe skip behavior when those inputs are absent.

### 5. Real-Run Verification

The implementation must be verified on the real `center60 s500_b4 priorcov` workflow, not only unit tests.

Required real verification:

- `post_process(...)` completes,
- common plotting completes,
- the new plots land in the expected run directory.

## Non-Goals

This design does not include:

- inventing approximate uncertainty products when covariance outputs do not exist,
- changing the scientific definition of `flux_scale`,
- redesigning the full plotting layout beyond the requested additions,
- reworking unrelated observation diagnostics.

## Recommended Next Step

After this spec is approved, write an implementation plan that:

1. locks the scaled-prior semantics with tests first,
2. adds observation-space post-process products,
3. adds the new concentration plot,
4. wires uncertainty products and reduction plotting,
5. verifies on the real priorcov result directory.
