# FourDEnVar Cycling, Jacobian, And Redistribution Design

Date: 2026-04-16

## Scope

This design covers four linked fixes in the `fourdenvar` assimilation path:

1. Cycling overlap prior propagation
2. Jacobian path binding and semantic validation
3. Regional posterior redistribution back to grid scale
4. `flux_scale` consistency between assimilation inputs and diagnostic outputs

This design does not change the mathematical objective function, does not redesign the regional state definition, and does not change the current choice that regional flux uses `mean` aggregation while Jacobian regional columns use `sum`.

## Problem Statement

The current FourDEnVar OSSE path shows three failure patterns:

1. Systematic posterior bias relative to truth
2. Local extreme values
3. Spatial patterns that often diverge from the expected truth-like structure

The highest-probability causes are structural:

1. Cycling overlap inheritance is not assembled by aligned time ids
2. Jacobian selection is not strictly bound to the experiment config and lacks semantic validation
3. Regional posterior redistribution uses an unstable signed-prior weighting rule

There is also a diagnostic consistency issue:

1. `prior_flux.nc` written for post-processing does not always represent the actual prior used by assimilation when `flux_scale != 1`

## Goals

1. Preserve cycling overlap updates, but make them time-aligned
2. Guarantee that FourDEnVar uses the Jacobian declared by the experiment config
3. Fail early when Jacobian dimensions or semantics do not match the experiment
4. Make regional-to-grid redistribution numerically stable and sign-preserving at the regional level
5. Ensure all prior/true/posterior diagnostic files match the actual assimilation semantics

## Non-Goals

1. No redesign of the state vector dimension itself
2. No change to the current optimizer choice
3. No change to `flux_aggregation_method: mean` and `jacobian_aggregation_method: sum`
4. No clipping-based spike suppression in the first implementation
5. No new fallback heuristics that silently choose alternate Jacobian files

## Design Overview

The implementation will be split into four bounded changes:

1. Replace window-to-window prior inheritance with explicit time-id stitching
2. Introduce a strict Jacobian resolution and validation layer
3. Replace signed-prior redistribution weights with non-negative magnitude-based templates
4. Write scaled prior outputs and true outputs with explicit semantic metadata

Each change is isolated enough to test independently, but the four together restore a coherent chain from prior construction through posterior diagnostics.

## Section 1: Cycling Overlap Prior Propagation

### Current Issue

The current cycling path stores the previous posterior and uses it as the next-cycle prior, but the inheritance logic is not defined in terms of aligned time ids. The intended behavior is to update only the overlapping portion of the next window and use original prior values for newly entered time steps.

### Required Behavior

For two consecutive windows:

- previous window: `T_prev`
- current window: `T_curr`

define:

- `T_overlap = intersection(T_prev, T_curr)`
- `T_new = T_curr - T_overlap`

The current-cycle prior must be assembled as follows:

1. For time ids in `T_overlap`, use previous-cycle posterior values
2. For time ids in `T_new`, use original prior values from the source prior file
3. Preserve the ordering of `T_curr`

No whole-window copying is allowed.

### Data Contract

`previous_posterior` must contain:

1. `flux`
2. `time_ids`
3. `time_coords`

`time_ids` is the canonical alignment key. It should be based on cycle step ids, not inferred from array positions.

### Assembly Algorithm

For each requested current-cycle time id:

1. If the time id exists in previous posterior, read the matching posterior slice
2. Otherwise read the matching slice from the original prior source
3. Concatenate slices in current-cycle order

### Failure Rules

The code must fail if:

1. A requested overlap id exists more than once in stored posterior data
2. A requested new id cannot be found in the original prior source
3. The assembled cycle prior shape differs from `window_length x n_state_space`

### Expected Effect

This preserves overlap updating while removing time-shift contamination across cycles.

## Section 2: Jacobian Path Binding And Semantic Validation

### Current Issue

The FourDEnVar path must not guess which Jacobian to use. Some Jacobian files encode full-month time dimensions, while others encode a single-window lag dimension. The code must treat the configured Jacobian file as part of the experiment definition.

### Required Behavior

`config['jacobian_file']` is mandatory for FourDEnVar.

The workflow is:

1. Resolve the configured Jacobian path
2. If the file does not exist, generate it using the existing Jacobian generation path
3. Re-open the generated file
4. Validate semantics before any assimilation step runs
5. Abort immediately if validation fails

### Validation Rules

The Jacobian validator must check:

1. `obs_time` count matches the expected observation time-step count implied by the experiment
2. `station` count matches `config['stations']`
3. `time` dimension equals `window_length`
4. `grid` dimension is compatible with the active state definition

Grid compatibility rules:

1. If regional aggregation is disabled, Jacobian grid dimension must match the active grid-state dimension
2. If regional aggregation is enabled, Jacobian grid dimension may be:
   - equal to `n_regions`, or
   - equal to a source grid dimension that can be legally aggregated using the active `region_map`

### Semantic Interpretation

For FourDEnVar:

1. `obs_time` means monthly observation time steps
2. `time` means single-window flux lag or single-window state length
3. `grid` means source-state grid dimension before or after regional aggregation

`time = 6` is valid when `window_length = 6`. It is not interpreted as full-month time.

### Resolution Rules

The system must not:

1. fall back to a default Jacobian filename
2. search alternate files silently
3. infer a Jacobian from directory contents

If a configured file is missing and generation fails, assimilation stops.

If generation succeeds but semantic validation fails, assimilation stops.

### Logging Requirements

Before the first cycle, log:

1. resolved Jacobian path
2. `obs_time`
3. `station`
4. `time`
5. `grid`
6. `window_length`
7. `obs_hours`
8. whether regional Jacobian aggregation is applied

## Section 3: Regional Posterior Redistribution

### Current Issue

Regional posterior results must be redistributed to grid scale for diagnostics and post-processing. The current signed-prior weighting approach is unstable in regions where the prior contains both positive and negative values or where the regional sum is close to zero.

### Required Behavior

Redistribution must:

1. preserve the regional posterior value at the region level
2. use non-negative spatial weights
3. avoid division by near-zero signed sums
4. preserve the posterior region sign as a region-level property

### Weight Construction

For each region and each time step:

1. Extract the grid-scale prior values for that region and time
2. Build a local template using `abs(prior_local)`
3. If the local template sum is below threshold, fall back to the region's monthly mean `abs(prior)` template
4. If the monthly template sum is still below threshold, use uniform weights
5. Normalize the chosen template to produce non-negative weights

### Redistribution Rule

The redistributed grid field for one region and one time step is:

`grid_flux = regional_flux * normalized_nonnegative_weights`

The sign comes only from `regional_flux`. The spatial pattern comes from the magnitude template.

### Fallback Order

The approved fallback order is:

1. local `abs(prior)` template
2. monthly mean `abs(prior)` template
3. uniform template

### Diagnostics

For each region and time step, the redistribution logic should be able to emit diagnostics describing:

1. which template mode was used: `local_abs`, `monthly_abs`, or `uniform`
2. template sum before normalization
3. maximum resulting weight

First implementation requirement:

1. generate warnings or structured diagnostics
2. do not hard-clip redistributed flux values

### Invariants

Redistribution must guarantee:

1. weights are never negative
2. weights sum to one over each region
3. no divide-by-zero path exists
4. grid redistribution does not invent mixed-sign weights inside one region

## Section 4: `flux_scale` And Diagnostic Consistency

### Current Issue

In OSSE mode, `flux_scale` is used to create a prior that differs from truth. Diagnostic outputs must reflect the actual prior used by assimilation. Otherwise the prior/posterior/true comparison becomes misleading.

### Required Semantics

1. `true_flux.nc` always represents the truth field
2. `true_flux.nc` is never scaled by `flux_scale`
3. `prior_flux.nc` always represents the actual prior used by assimilation
4. If the active experiment defines `prior = flux_scale * truth`, then `prior_flux.nc` must be the scaled prior

### Optional Audit Output

The system may additionally write:

1. `prior_flux_raw.nc`

This file is for traceability only and must not be the default source for post-processing comparisons.

### Metadata Requirements

The following attributes should be written to prior, true, and posterior outputs where applicable:

1. `flux_scale`
2. `source_role`
3. `source_file`
4. `jacobian_file`
5. `use_regional_aggregation`
6. `window_length`
7. `cycle_interval`

Suggested `source_role` values:

1. `assimilation_prior`
2. `assimilation_prior_raw`
3. `true_flux`
4. `posterior_flux`

## Module-Level Change Plan

### `src/fourdenvar/cycling_fourdenvar.py`

Change responsibilities:

1. store `time_ids` and `time_coords` with `previous_posterior`
2. replace array-position inheritance with time-id-based stitching
3. require configured `jacobian_file`
4. resolve and validate Jacobian before cycling begins
5. write scaled `prior_flux.nc`
6. write real `true_flux.nc`

### Jacobian Resolution Layer

Add or refactor helper functions to provide:

1. path resolution from config
2. existence check
3. on-demand generation
4. semantic validation

`extract_jacobian_for_cycle()` should assume upstream validation is already complete and focus only on cycle slicing plus legal regional aggregation.

### `src/utils/regional_aggregation.py`

Change responsibilities:

1. replace signed-prior redistribution weighting
2. implement local/monthly/uniform fallback chain
3. preserve non-negative normalized weights
4. provide redistribution diagnostics

### `src/post_process.py`

Change responsibilities:

1. consume the scaled `prior_flux.nc` as the default prior diagnostic product
2. treat `true_flux.nc` as the unscaled truth product
3. optionally ignore `prior_flux_raw.nc` in default plotting paths

## Testing Strategy

### Cycling Overlap Tests

Add tests that verify:

1. overlap time ids inherit previous posterior values
2. new time ids inherit original prior values
3. assembled cycle prior preserves requested time order

### Jacobian Validation Tests

Add tests that verify:

1. missing `jacobian_file` causes an immediate config error
2. missing configured file triggers generation
3. `time != window_length` fails validation
4. `obs_time` mismatch fails validation
5. incompatible `grid` semantics fail validation

### Redistribution Tests

Add tests that verify:

1. all-positive prior produces normalized non-negative weights
2. mixed-sign prior with near-zero sum still yields stable non-negative weights
3. zero-information regions fall back to monthly template, then uniform if needed
4. each region's redistribution weights sum to one

### Diagnostic Consistency Tests

Add tests that verify:

1. written `prior_flux.nc` equals the actual scaled assimilation prior
2. written `true_flux.nc` is not scaled
3. output metadata reflects experiment semantics

## Error Handling

The implementation must fail hard for:

1. missing FourDEnVar `jacobian_file` config
2. missing configured Jacobian after generation attempt
3. Jacobian semantic mismatch
4. overlap assembly shape mismatch
5. missing original-prior time slices during cycle assembly

The implementation should warn, not fail, for:

1. redistribution fallback from local template to monthly template
2. redistribution fallback from monthly template to uniform template
3. unusually concentrated redistribution weights

## Rollout Order

Implementation should proceed in this order:

1. cycling overlap stitching
2. Jacobian resolution and validation
3. redistribution redesign
4. prior/true output consistency
5. tests and diagnostics

## Acceptance Criteria

This design is complete when implementation can demonstrate:

1. overlap windows inherit only aligned overlapping posterior slices
2. FourDEnVar never silently uses an unintended Jacobian
3. regional redistribution produces no negative weights and no near-zero-sum blow-up
4. post-processing compares posterior against the actual scaled prior and unscaled truth
5. the new failure modes are explicit and early
