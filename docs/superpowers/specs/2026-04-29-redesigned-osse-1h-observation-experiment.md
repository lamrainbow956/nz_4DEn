# Redesigned OSSE 1h Observation Experiment

## Goal

Test whether the redesigned-OSSE monthly flux recovery gap is driven primarily by weak observation constraint rather than by the hourly-native FourDEnVar operator itself.

## Background

The redesigned OSSE already established three important facts:

1. the old scalar-truth shortcut has been removed
2. the hourly-native observation operator fits observation space very well
3. monthly posterior flux still does not beat the prior

That leaves two leading explanations:

- observation information is still too sparse
- state freedom and prior regularization remain too permissive

The cleanest next experiment is to increase observation frequency while holding the state definition fixed.

## Hypothesis

If the main problem is weak observation constraint, then increasing observation frequency from `3h` to `1h` should improve monthly flux recovery under the same hourly-native FourDEnVar chain.

If monthly flux still does not improve, then the bottleneck is more likely to be:

- state dimension
- `B/R` weighting
- temporal or regional regularization design

## Experiment Matrix

Use the redesigned OSSE setup and keep all physics, truth, and state settings fixed.

### Baseline

- redesigned OSSE with `3h` observations

Reuse the existing redesigned-OSSE result as the comparison baseline.

### Experiment

- redesigned OSSE with `1h` observations

This changes only observation frequency and observation aggregation.

## Controlled Variables

The following must remain unchanged between the baseline and the `1h` experiment:

- hourly-native FourDEnVar observation operator
- redesigned truth file `true_flux_osse_v2.nc`
- prior flux
- prior-coverage domain
- `40-region` prior-coverage region map
- `B_spatial_corr_len = 500 km`
- `B_scale_static = 1.2e-07`
- `B_scale_flow = 6.0e-08`
- state definition

Only observation temporal resolution should change.

## Config Changes

Create a dedicated `1h` config based on the redesigned-OSSE baseline.

Recommended file:

- `config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_1hobs.yml`

Relative to the baseline, change only:

- `obs_agg: 1h`
- `sub_daily_agg: 1h`
- `obs_hours`: from 8 daily samples to all 24 hourly samples
- `biosynthType`: point to a distinct `1h` synthetic observation file
- `name`: include an explicit `1hobs` label

## Synthetic Observation Artifact

Generate a dedicated `1h` synthetic observation file from the same redesigned truth:

- `synth_Biome_CenW_OSSEv2_redesigned_1h.nc`

This file must be built from:

- redesigned `true_flux_osse_v2.nc`
- hourly-native response
- hourly observation timestamps consistent with the `1h` config

## Result Naming

Recommended result names:

- baseline:
  - `..._priorcov_redesigned_osse_2023_08`
- `1h obs`:
  - `..._priorcov_redesigned_osse_1hobs_2023_08`

## Evaluation Metrics

Evaluate both runs in two main layers.

### 1. Observation Space

- `post RMSE(obs)`
- `post corr(obs)`

This checks whether the `1h` run remains numerically stable and observationally consistent.

### 2. Monthly Flux Space

- `post RMSE(monthly lat-lon flux)`
- `post corr(monthly lat-lon flux)`
- `post mean_abs / true mean_abs`

This is the primary scientific target.

## Decision Rules

Interpret the experiment as follows:

1. If `1h obs` significantly improves monthly flux recovery relative to the `3h` baseline, then weak observation constraint is the leading problem.
2. If `1h obs` preserves strong observation-space fit but monthly flux still does not improve, then the bottleneck is more likely state freedom or regularization design.
3. If `1h obs` improves both observation fit and monthly flux, then future effort should prioritize stronger observation information before state-dimension redesign.

## Success Threshold

The first meaningful success condition is:

- monthly posterior flux moves closer to the truth than in the `3h` baseline

The strongest success condition is:

- `post RMSE(monthly flux) < prior RMSE(monthly flux)`

## Non-Goals

This experiment does not change:

- the hourly-native operator logic
- Jacobian source path
- redesigned truth generation
- region map
- `B` formulation
- state dimension

Those remain separate follow-on questions if observation-frequency improvement is insufficient.
