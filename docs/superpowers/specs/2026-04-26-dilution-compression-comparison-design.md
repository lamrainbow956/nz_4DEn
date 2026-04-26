# Dilution Compression Comparison Design

## Context

The current `rawobs` experiment path proved that, for the active `center60 priorcov native40` setup, using the existing `67-grid` Jacobian through:

- the old compressed Jacobian path, and
- the experimental `H_raw * S` path

produces identical `y_prior` for the same scaled prior flux.

That result does **not** test the user's core hypothesis. The active Jacobian file,
`input_dir/jacobian/jacobian_grid3_2023_08.nc`, is already a compressed product of
raw dilution. The current `native40` region map is also a one-to-one native-region
subset, not a many-to-one merge. Therefore the real unresolved question is upstream:

> How much error is introduced by compressing raw dilution in space and time before
> it becomes the Jacobian used for concentration calculation?

This design defines a first-pass, offline comparison focused on `cycle_001`.

## Goal

Build a reproducible offline comparison that isolates dilution compression error for
`cycle_001`, and quantifies its impact on modeled concentration response (`Hx`) for
the same assimilation prior flux.

The comparison must separate:

- spatial compression error
- temporal compression error
- combined space-plus-time compression error

## Scope

In scope:

- `cycle_001` only
- `HXW` and `YC`
- the existing prior-coverage configuration family
- the same scaled assimilation prior used by FourDEnVar (`flux_scale = 0.5`)
- offline comparison only

Out of scope:

- changing the assimilation engine
- changing the Jacobian construction path
- changing plotting inside the standard run pipeline
- whole-month comparison in the first pass

## Compared Objects

The comparison operates on four representations for the same `cycle_001` observation
window.

### 1. `D_raw`

Raw dilution read directly from the underlying `dilution_YYYYMMDDTHH.nc` files used
by `construct_jacobian.py`, before any Jacobian-grid spatial compression or `3h`
temporal aggregation.

### 2. `D_space`

Dilution after applying the same spatial compression logic currently used in
`construct_jacobian.py`, but before `3h` temporal resampling.

This must reuse the same aggregation rule currently used by production code so the
comparison reflects the actual implementation, not an approximation.

### 3. `D_time`

Dilution after applying the current temporal aggregation logic while keeping the
comparison anchored to the raw representation as far as possible.

The purpose is not to invent a separate scientific product, but to isolate the
contribution of time compression to downstream `Hx` error.

### 4. `D_space_time`

Dilution after the full current compression chain:

- spatial compression to Jacobian grid
- temporal aggregation to `sub_daily_agg`

This is the dilution-level representation most directly corresponding to the current
compressed Jacobian path.

## Comparison Outputs

The script must produce both dilution-level and concentration-response-level
comparisons.

### Dilution-level outputs

For the four representations above, compute differences for:

- `raw -> space`
- `raw -> time`
- `raw -> space_time`
- `space -> space_time`

Required statistics:

- RMSE
- mean absolute difference
- max absolute difference
- relative RMSE where meaningful

These statistics must be broken out by:

- station
- observation time
- lag bin

### Concentration-response outputs

Using the same scaled assimilation prior flux, compute:

- `Hx_raw`
- `Hx_space`
- `Hx_time`
- `Hx_space_time`

Then compare:

- `Hx_raw - Hx_space`
- `Hx_raw - Hx_time`
- `Hx_raw - Hx_space_time`
- `Hx_space - Hx_space_time`

Required statistics:

- RMSE
- max absolute difference
- bias
- correlation coefficient

## Prior Flux Semantics

All `Hx` comparisons must use the **assimilation prior**, not source prior and not
true flux.

For this experiment family:

- `true_flux` remains the unscaled truth
- `assimilation prior = flux_scale * true/source prior`
- here `flux_scale = 0.5`

The script must explicitly use the scaled prior semantics already enforced in the
current FourDEnVar output chain.

## Implementation Shape

This work should start as a standalone offline analysis script, not as a change to
the main assimilation path.

Recommended artifact:

- `scripts/compare_dilution_compression.py`

The script should:

1. identify the `cycle_001` observation window and the associated dilution files
2. load raw dilution for that window
3. reproduce the current spatial compression step
4. reproduce the current temporal aggregation step
5. compute `Hx` using the same scaled prior for all compared paths
6. write machine-readable outputs and a human-readable figure

## Reuse Requirements

The comparison should reuse existing project logic wherever possible.

Must reuse or mirror exactly:

- the same raw dilution files currently used by `construct_jacobian.py`
- the same spatial compression rule currently applied in `grid_weight_mean(...)`
- the same temporal aggregation rule currently used in `construct_jacobian.py`
- the same cycle/window semantics used by cycling FourDEnVar

This is important because the goal is to quantify error from the current production
compression chain, not from a recreated approximation.

## Output Artifacts

The first implementation should produce:

- `results/dilution_comparison_cycle001_s500_b4_priorcov.json`
- `results/dilution_comparison_cycle001_s500_b4_priorcov.nc`
- `results/dilution_comparison_cycle001_s500_b4_priorcov.png`

The JSON should contain the scalar statistics and metadata.

The NetCDF should contain intermediate comparable arrays needed for follow-up
analysis.

The figure should show `HXW` and `YC` in separate panels with:

- `Hx_raw`
- `Hx_space`
- `Hx_time`
- `Hx_space_time`

## Acceptance Criteria

The work is accepted when all of the following are true:

1. `cycle_001` raw dilution files are identified and loaded reproducibly.
2. Spatial-only, temporal-only, and combined compression effects are reported
   separately.
3. All `Hx` comparisons use the same scaled assimilation prior.
4. Results are saved as both statistics and visualization artifacts.
5. The output supports a direct conclusion about whether the dominant error source is
   spatial compression, temporal compression, or their combination, and whether the
   induced `Hx` error is large enough to matter for assimilation decisions.

## Expected Next Step

After this spec is approved, the implementation plan should focus on a minimal offline
comparison workflow for `cycle_001`. If the result shows meaningful `Hx` error, the
next spec can decide whether raw-dilution handling needs to move into the assimilation
path itself.
