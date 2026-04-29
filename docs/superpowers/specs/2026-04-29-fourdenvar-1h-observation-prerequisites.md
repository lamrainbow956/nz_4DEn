# FourDEnVar 1h Observation Prerequisites

## Goal

Enable a scientifically valid `1h`-observation redesigned-OSSE experiment by removing the current coupling between:

- monthly observation timeline length
- cycle observation-step count
- operator lag-bin count

## Problem

The current hourly-native FourDEnVar runtime is still structurally tied to the compressed monthly Jacobian metadata:

- `get_n_time_steps()` reads `obs_time` from `jacobian_grid3_2023_08.nc`
- that file has `obs_time = 248`, which is the `3h` monthly timeline
- `window_length` is used both for:
  - per-cycle observation window length
  - operator lag-bin count

This is self-consistent for the existing `3h` redesigned OSSE because:

- `window_length = 8`
- `sub_daily_agg = 3h`
- `8 * 3h = 24h`

But it is not valid for a `1h` experiment. If only the config is changed to `1h`:

- the monthly timeline still stays at `248` instead of `744`, or
- the operator backward window collapses from `24h` to `8h`

Either outcome invalidates the intended comparison.

## Required Decoupling

The runtime must separate three concepts that are currently entangled.

### 1. Monthly observation timeline length

This should come from the actual observation product being assimilated, not from the compressed Jacobian file metadata.

For a `1h` observation experiment over August 2023, the monthly observation timeline should be `744` hourly steps, not `248`.

### 2. Per-cycle observation-step count

This controls how many observation steps belong to a cycle window.

For a `3h` experiment with a `24h` cycle window:

- `cycle_obs_window_steps = 8`

For a `1h` experiment with the same `24h` cycle window:

- `cycle_obs_window_steps = 24`

### 3. Operator lag-bin count

This controls the hourly-native backward operator support length.

For a `24h` backward window:

- `operator_lag_bins = 8` under `3h`
- `operator_lag_bins = 24` under `1h`

This should no longer be implicitly assumed equal to the cycle observation-step count.

## Target Runtime Semantics

After decoupling, a valid `1h` redesigned-OSSE experiment should be able to express:

- monthly timeline: `744` observation steps
- cycle observation window: `24` hourly observations
- operator lag support: `24` hourly lag bins
- cycle interval: still configurable independently, e.g. `6h`

The `3h` redesigned-OSSE baseline should remain expressible as:

- monthly timeline: `248`
- cycle observation window: `8`
- operator lag support: `8`

## Recommended Control Fields

The runtime should move toward explicit control fields rather than overloading `window_length`.

Recommended fields:

- `cycle_obs_window_steps`
- `operator_lag_bins`

`window_length` should either be retired from this path or reduced to a clearly single-purpose alias.

## Scope

This prerequisite change should only do the minimum required to make a valid `1h` experiment possible.

It should not yet change:

- hourly-native operator physics
- redesigned truth generation
- state dimension
- `B` formulation
- region map

## Acceptance Criteria

This prerequisite work is complete when:

1. monthly observation count is derived from the real observation timeline rather than compressed Jacobian metadata
2. cycle observation-step count can differ from operator lag-bin count
3. a `1h` redesigned-OSSE config can represent a full August hourly timeline without collapsing the operator backward window
4. the existing `3h` redesigned-OSSE baseline still runs unchanged in scientific meaning
