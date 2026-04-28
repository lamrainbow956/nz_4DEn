# FourDEnVar Hourly Native Response Path Design

## Context

The current late-temporal-aggregation work improved the **cycle-level observation-operator path**
inside `cycling_fourdenvar.py`, but it still consumes `jacobian_grid3_2023_08.nc` as its source.

That source file is already compressed in two ways:

- spatially aggregated from raw dilution onto the native Jacobian grid
- temporally aggregated with `resample(...).sum()` into 3-hour bins

Recent diagnostics showed:

- spatial compression is numerically negligible for the current cycle-001 comparison
- temporal compression is the dominant source of `Hx` error

This means the current late-temporal path is still built on a temporally compressed Jacobian source.
That is not sufficient for clean scientific comparison, because future "old vs new" comparisons can
still be misled by the already-compressed input operator.

## Problem

The project currently mixes two meanings of "late temporal aggregation":

1. **cycle-level late aggregation**
   - `cycling_fourdenvar.py` aggregates `Hx`, `y`, and `R` later in observation space
2. **source-level late aggregation**
   - the Jacobian source itself would need to preserve hourly native response before any 3-hour time compression

Only (1) is currently implemented.

Without (2), the comparison baseline remains contaminated by pre-aggregated source response, and the
assimilation result cannot be interpreted as a true "hourly native response" experiment.

## Goal

Introduce a new, explicit **hourly native response path** for cycling FourDEnVar:

- preserve hourly native response as a first-class source product
- allow cycling to consume that hourly native response directly
- keep the existing compressed Jacobian file available only as a baseline/control path
- make "compressed Jacobian" vs "hourly native response" an explicit experiment label

## Non-Goals

This design does not:

- redesign the regional state space
- redesign `B`, localization, or optimizer behavior
- move prior-flux time averaging yet
- remove the existing compressed Jacobian path entirely
- replace spatial compression in this phase

## Proposed Behavior

### Old baseline path

The old path remains:

- source: compressed Jacobian file
- temporal behavior: already resampled/summed before cycling
- usage: historical baseline / control experiment

This path must be clearly labeled as:

- `compressed_jacobian_path`

### New target path

The new path should be:

- source: hourly native response
- temporal behavior: no source-level 3-hour compression
- cycle behavior:
  - extract hourly native response for the cycle
  - build `H_eff = A H_hourly E`
  - aggregate `y` with the same `A`
  - transform `R` as `A R A^T`

This path must be clearly labeled as:

- `hourly_native_response_path`

## Architecture

### 1. Source products

`construct_jacobian.py` should no longer expose only one effective output form.

It should support two distinct products:

- compressed Jacobian output
  - current behavior, preserved for baseline runs
- hourly native response output
  - new behavior, used by the corrected cycling path

The hourly-native product does not need to change spatial compression in this phase; it only needs
to preserve hourly time resolution before the current `3h` temporal resampling step.

### 2. Cycling source selection

`cycling_fourdenvar.py` should select between the two source paths explicitly:

- `use_late_temporal_aggregation: false`
  - old compressed-Jacobian path
- `use_late_temporal_aggregation: true`
  - new hourly-native-response path

The distinction must be real at the source-input level, not only at the cycle-operator level.

### 3. Result semantics

All future comparisons must state which operator path was used:

- compressed Jacobian source
- hourly native response source

This should appear in:

- config
- cycle diagnostics
- result notes

## Code Boundaries

### Files expected to change

- `src/construct_jacobian.py`
  - preserve and expose hourly native response as a real source path
- `src/fourdenvar/cycling_fourdenvar.py`
  - consume hourly native response when late temporal aggregation is enabled
- helper modules already introduced for late aggregation
- targeted tests covering:
  - source response preservation
  - cycle-level use of hourly native response
  - explicit distinction from compressed-Jacobian path

### Files that should stay stable in this phase

- `src/fourdenvar/engine.py`
- `src/construct_flux_vec.py`
- `B` construction
- posterior plotting semantics, except for new diagnostics labels if needed

## Diagnostics Requirements

The new path must record enough information to prove it is no longer sourcing from a compressed
Jacobian product.

At minimum:

- hourly native response was selected
- aggregated `Hx` was formed from hourly response
- cycle diagnostics contain:
  - hourly `Hx`
  - aggregated `Hx`
  - aggregated `y`
  - summary statistics

## Risks

### Risk 1: False scientific comparison

If the old compressed source and new hourly source are not clearly separated, future result tables
will be misleading.

Mitigation:

- enforce explicit config gates
- document path identity in result notes

### Risk 2: Increased runtime

Hourly native response will be heavier than the compressed Jacobian source.

Mitigation:

- keep cycle-bounded extraction
- avoid month-wide dense hourly materialization where possible

### Risk 3: Mixing with flux-time changes

If prior-flux temporal treatment changes at the same time, attribution is lost.

Mitigation:

- keep prior-flux time averaging unchanged in this phase
- defer that as a separate follow-up spec

## Testing Strategy

Implementation must be validated at three levels:

1. unit tests for hourly-native-response preservation
2. cycle-level tests proving the late path uses hourly native response semantics
3. real-run validation on the current `priorcov_rawobs` config

The success criterion is:

- the new path no longer depends on a temporally compressed Jacobian source
- the old compressed path remains available as a control
- results can be compared without ambiguity about the operator source

## Success Criteria

This design is complete when:

- cycling late-temporal mode consumes hourly native response directly
- old compressed Jacobian input remains available only as the control path
- diagnostics and docs make the distinction explicit
- future assimilation comparisons are no longer source-operator ambiguous

## Follow-Up

After this design, the next likely step is:

- evaluate whether prior-flux temporal averaging should also move later

That remains a separate axis and should not be mixed into this change.
