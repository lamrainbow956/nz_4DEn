# Redesigned OSSE State-Dimension Experiments

## Goal

Test whether the redesigned-OSSE monthly flux recovery gap is primarily caused by excessive state freedom rather than by the hourly-native observation operator itself.

## Background

The redesigned OSSE already removed the old scalar-truth shortcut:

- `true_flux` is no longer a single global multiple of `prior_flux`
- hourly-native FourDEnVar fits observation space very well
- monthly lat-lon posterior flux still does not beat the prior

Current evidence suggests the main remaining issue is strong underdetermination:

- roughly `40 regions x 15 time bins ~= 600` controls per cycle
- roughly `6` aggregated observations per cycle

This creates a large null space where the inversion can use high-frequency compensating updates to fit observations without recovering the correct monthly flux field.

## Hypothesis

The monthly flux recovery gap is driven mainly by excessive state dimension, especially in the time direction.

If that is true, then reducing time-bin freedom, and optionally region freedom, should:

- slightly weaken observation-space fit, or leave it similar
- improve monthly flux recovery
- reduce the tendency to use high-frequency cycle-to-cycle corrections

## Experiment Matrix

Use the redesigned OSSE setup and keep all physics, truth, and observation inputs fixed.

### Baseline

- `40 regions x 15 time bins`

Reuse the current redesigned-OSSE result as the baseline where possible.

### Experiment A

- `40 regions x 8 time bins`

Purpose:

- isolate the effect of reducing time freedom while keeping spatial regionalization unchanged

### Experiment B

- `24 regions x 8 time bins`

Purpose:

- test whether additional reduction of spatial freedom further improves monthly flux recovery

## Controlled Variables

The following must remain unchanged across the matrix:

- hourly-native FourDEnVar observation operator
- redesigned truth file
- redesigned synthetic observation file
- prior-coverage domain
- `B_spatial_corr_len = 500 km`
- `B_scale_static = 1.2e-07`
- `B_scale_flow = 6.0e-08`

Only the state dimension should change.

## Naming

Recommended config names:

- baseline:
  - `config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml`
- `40 x 8`:
  - `config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_t8.yml`
- `24 x 8`:
  - `config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_r24_t8.yml`

Recommended result labels:

- baseline:
  - `..._priorcov_redesigned_osse_2023_08`
- `40 x 8`:
  - `..._priorcov_redesigned_osse_t8_2023_08`
- `24 x 8`:
  - `..._priorcov_redesigned_osse_r24_t8_2023_08`

## Evaluation Metrics

Evaluate each run in three layers.

### 1. Observation Space

- `post RMSE(obs)`
- `post corr(obs)`

This checks that reduced freedom does not collapse the observation fit.

### 2. Monthly Flux Space

- `post RMSE(monthly lat-lon flux)`
- `post corr(monthly lat-lon flux)`
- `post mean_abs / true mean_abs`

This is the primary recovery target.

### 3. Structural Diagnostics

- observation-to-state ratio
- `J_posterior mean`
- whether cycles still routinely hit the iteration limit

This checks whether the problem becomes less strongly underdetermined.

## Decision Rules

Interpret results with the following logic:

1. If `40 x 8` improves monthly flux while observation fit remains acceptable, then excessive time freedom is the primary issue.
2. If `24 x 8` improves monthly flux further, then the overall state dimension is too large for the available observations.
3. If neither experiment improves monthly flux, the next priority shifts to:
   - `B/R` weighting
   - explicit time-smoothing constraints
   - deeper identifiability limits in the redesigned OSSE itself

## Success Threshold

The first meaningful success condition is not perfect observation fit.

The first success condition is:

- monthly posterior flux starts moving below the prior monthly RMSE

That is, the experiment becomes useful as soon as:

- `post RMSE(monthly flux) < prior RMSE(monthly flux)`

## Non-Goals

This experiment set does not yet change:

- hourly-native operator logic
- Jacobian source path
- synthetic-truth design
- flux temporal averaging design
- `B` formulation itself

Those belong to later stages if state-dimension reduction is insufficient.
