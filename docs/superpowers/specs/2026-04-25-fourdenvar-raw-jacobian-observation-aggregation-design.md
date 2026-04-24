# FourDEnVar Raw-Jacobian Observation-Aggregation Design

## Goal

Redefine the FourDEnVar assimilation chain so that flux and dilution/Jacobian are no longer aggregated before concentration calculation.

The new target architecture is:

- keep the control state in regional space,
- expand regional perturbations onto the raw flux field through a fixed shape operator,
- compute simulated concentrations with the raw, unaggregated transport response,
- aggregate only in observation space before evaluating the cost function.

This design is motivated by the current concern that pre-aggregating dilution into a compressed Jacobian introduces concentration errors before the inversion even compares model and observations.

## Problem Statement

The current chain mixes physics compression and inversion definition too early.

Today, the workflow effectively does some combination of:

- aggregate flux in space and time before building the inversion state,
- aggregate dilution/Jacobian in space and time before evaluating `H x`,
- compare observations against a concentration prediction built from already-compressed physics.

That creates two scientific problems:

1. Concentration error can be introduced by pre-aggregation.
   If dilution is compressed before concentration is computed, then `H x` no longer reflects the raw transport response. Any aggregation bias contaminates the model-observation mismatch directly.

2. Flux aggregation and Jacobian aggregation become entangled.
   The current design makes it hard to separate:
   - what belongs to the state definition,
   - what belongs to transport physics,
   - what belongs to observation-space averaging.

The desired behavior is different:

- keep regional control variables,
- keep raw transport response,
- move aggregation to observation space only.

## Scientific Semantics

The redesigned inversion should use five linear objects:

- `z`: regional control state
- `S`: region-to-raw-flux shape operator
- `H_raw`: raw observation operator built from unaggregated dilution/Jacobian
- `A`: observation-space aggregation operator
- `R_agg = A R_raw A^T`: aggregated observation-error covariance

The state-to-observation path becomes:

1. Define the raw flux field:
   - `x_raw = x_prior_raw + S z`

2. Compute raw simulated concentrations:
   - `y_hat_raw = H_raw x_raw`

3. Aggregate observations and predictions consistently:
   - `y_agg = A y_raw`
   - `y_hat_agg = A y_hat_raw`

4. Evaluate the observation term in aggregated observation space:
   - `J_o = (y_agg - y_hat_agg)^T R_agg^{-1} (y_agg - y_hat_agg)`

This changes the inversion definition, but it preserves linearity as long as `S` and `A` are fixed linear operators.

The effective Jacobian seen by the optimizer is then:

- `H_eff = A H_raw S`

The key scientific change is that aggregation is no longer allowed to alter transport physics before concentration is computed.

## State Definition

The control vector remains regional.

This design does not propose switching to raw-grid control variables. The intent is:

- preserve the current regional prior-error modeling strategy,
- preserve the current regional `B` structure,
- avoid exploding the state dimension,
- change only where and how aggregation occurs relative to transport.

Each regional control variable `z_r` represents a signed perturbation:

- `z_r > 0`: more emission / less uptake
- `z_r < 0`: more uptake / less emission

The sign convention follows the existing flux convention:

- negative flux means uptake,
- positive flux means emission.

## Region-To-Raw Flux Operator `S`

`S` is required even though post-hoc redistribution should no longer define the inversion itself.

This design distinguishes two concepts that should not be conflated:

1. A forward-model mapping from regional state to raw flux field.
2. A post-processing redistribution used only to visualize posterior fields after the inversion.

The redesign keeps the first and aims to remove the second from the scientific core of the inversion.

### Template Choice

`S` should use a fixed, non-negative spatial template within each region.

Recommended definition:

- derive each regional template from `abs(reference_prior_flux)`,
- normalize that template within the region,
- let the sign and amplitude come from `z_r`, not from the template itself.

This is preferred over using signed prior flux because:

- signed templates would encode uptake/emission structure inside `S`,
- that would blur the role of `z_r`,
- positive and negative cancellation would make template normalization unstable.

So the intended separation is:

- template controls where the perturbation is distributed,
- `z_r` controls whether the perturbation is toward more emission or more uptake.

### Reference Field Choice

The spatial template should come from a fixed reference field, not from an iteration-dependent state.

Recommended reference:

- a fixed monthly baseline prior for the experiment window,
- or a fixed monthly climatology if a more stable reference is preferred.

Using a fixed reference keeps `S` stable throughout the inversion and avoids re-defining the forward operator during optimization.

## Observation Aggregation Operator `A`

`A` is the only place where observation resolution reduction should occur.

This means:

- no pre-aggregation of flux for inversion,
- no pre-aggregation of dilution/Jacobian for inversion,
- only after raw simulated concentrations are produced may observations and predictions be aggregated.

Examples:

- if the inversion should work at `3h`, then `A` maps raw `1h` observation-space values to `3h`,
- if the inversion should work at `1h`, then `A` is effectively the identity.

This also means that the question of whether the observation vector is `1h` or `3h` is conceptually separate from whether dilution is aggregated before concentration calculation.

## Observation Error Covariance

The redesign requires transforming observation error consistently with `A`.

If:

- `y_agg = A y_raw`

then the observation error covariance must become:

- `R_agg = A R_raw A^T`

This is not optional.

Re-using the old aggregated `R` without regard to `A` would make the new cost function internally inconsistent, even if `y_hat_raw` were computed correctly.

## Replacement Of Current Aggregation Steps

The redesign should remove these steps from the inversion-defining path:

- flux spatial aggregation before inversion,
- flux temporal aggregation before inversion,
- dilution spatial aggregation before inversion,
- dilution temporal aggregation before inversion,
- direct use of a pre-compressed Jacobian as the scientific definition of the observation operator.

The redesign should preserve:

- regional control-state definition,
- regional prior-error modeling,
- cycling structure,
- posterior reporting infrastructure.

The redesign should add or formalize:

- `S` for regional-to-raw flux expansion,
- `H_raw` for raw transport response,
- `A` for observation-space aggregation,
- `R_agg` as the transformed observation covariance,
- posterior expansion through the same `S` when raw-grid outputs are needed.

## Solver And Performance Implications

The new formulation remains linear, but it shifts cost from state compression to observation-side computation.

Expected effects:

1. Larger observation-side objects.
   Raw response and raw observation vectors will be larger than the current aggregated products.

2. Higher memory pressure if implemented as explicit dense matrices.
   Explicitly storing `H_raw` or `H_eff = A H_raw S` may be prohibitively expensive.

3. Better physical fidelity in concentration calculation.
   The expected gain is that concentration mismatch is no longer distorted by pre-aggregation of dilution/Jacobian.

Because of this, the recommended engineering style is operator-based, not dense-matrix-first.

Preferred implementation style:

- treat `S` as a state-to-raw-flux operator,
- treat `A` as an observation aggregation operator,
- evaluate `A(H_raw(S z)))` through matvec-style operations,
- avoid materializing full dense matrices unless profiling shows it is safe.

## File-Level Impact

Primary code areas likely affected:

- `src/construct_flux_vec.py`
- `src/construct_jacobian.py`
- `src/fourdenvar/engine.py`
- `src/fourdenvar/cycling_fourdenvar.py`
- `src/utils/regional_aggregation.py`

Expected role changes:

- `construct_flux_vec.py`
  - stop preparing an inversion-defining aggregated flux state,
  - provide raw prior flux inputs and the ingredients needed to build `S`.

- `construct_jacobian.py`
  - stop defining the inversion around pre-aggregated Jacobian products,
  - preserve the raw response needed for `H_raw` or a mathematically equivalent operator form.

- `engine.py`
  - evaluate the cost function in aggregated observation space using `A`,
  - use `R_agg = A R_raw A^T`,
  - optimize against the effective operator `A H_raw S`.

- `cycling_fourdenvar.py`
  - carry the new operator chain through cycling windows,
  - save posterior regional state cleanly,
  - expand to raw flux products through `S` only when needed for reporting or plotting.

## Recommended Delivery Strategy

This should not be implemented as an immediate full replacement of the current production path.

Recommended sequence:

1. Build an offline comparator.
   For the same regional perturbation `z`, compare:
   - the current compressed-Jacobian `H x`,
   - the new `raw -> A` `H x`.

   Goal:
   quantify whether pre-aggregation is actually producing the concentration error suspected by the user.

2. Build an experimental operator-based FourDEnVar path.
   Keep the current path intact, and add a limited-scope experimental path that:
   - uses regional state,
   - uses raw transport response,
   - aggregates only in observation space.

3. Promote only after real-run evidence.
   If the experimental path improves concentration fidelity and assimilation performance, then it can replace the current aggregated-Jacobian path.

This sequence reduces risk while still targeting the actual scientific issue.

## Validation Requirements

Implementation should not be considered complete until all of the following are true.

### 1. Forward Consistency

For a fixed regional perturbation `z`:

- the new path produces `y_hat_raw`,
- the aggregated prediction is formed only as `A y_hat_raw`,
- no pre-aggregated Jacobian is used in place of raw transport physics.

### 2. Error-Covariance Consistency

For any aggregated observation experiment:

- `R_agg = A R_raw A^T` is used,
- not an unrelated legacy `R`.

### 3. Operator Consistency

Posterior raw flux fields, when requested, must be generated through the same `S` used in the forward model.

There should no longer be a separate scientific definition of posterior redistribution.

### 4. Experimental Comparison

The project must include a controlled comparison showing the difference between:

- old compressed-physics `H x`,
- new raw-physics-then-aggregate `H x`.

This comparison is required before claiming that the redesign improves inversion quality.

### 5. Real Assimilation Verification

At least one real target workflow, such as the current `center60 / s500_b4` line, must be run through the experimental path and evaluated for:

- concentration agreement,
- optimization behavior,
- memory/runtime feasibility.

## Non-Goals

This design does not include:

- switching the control state from regional to full raw-grid resolution,
- redesigning unrelated plotting workflows,
- changing the flux sign convention,
- defining a new prior-error model beyond preserving the regional-state formulation,
- guaranteeing that the new path is cheaper than the current one.

## Recommended Next Step

After this spec is approved, the implementation plan should be split into two stages:

1. diagnostic stage:
   - build the offline `H x` comparator,
   - measure the error introduced by current pre-aggregation;

2. experimental assimilation stage:
   - implement the operator-based `S / H_raw / A / R_agg` path for a limited workflow,
   - verify whether it improves assimilation behavior enough to justify broader migration.
