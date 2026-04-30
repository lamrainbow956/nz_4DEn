# Redesigned OSSE Update Direction Diagnostics

## Context

The hourly-native FourDEnVar chain now fits redesigned OSSE observations well, but monthly flux recovery remains worse than the scaled prior. Recent diagnostics narrowed the failure mode:

- Reducing state-time bins (`40x15 -> 40x8`) improves or preserves observation fit but worsens monthly flux RMSE.
- Reducing both region and time dimensions (`24x8`) also worsens monthly flux RMSE.
- In monthly lat-lon space, posterior increments are mostly orthogonal to the truth increment.
- In regional monthly space, the `40x15` and `40x8` posterior increments are nearly opposite to the truth increments.
- The current region-template space can represent a meaningful portion of the truth increment, so the issue is not simply that the truth is outside the state space.

The next step is to diagnose why the optimizer chooses a region-level monthly update direction that is inconsistent with the OSSE truth.

## Goals

1. Determine whether positive regional flux increments have the expected sign in observation space.
2. Determine whether the OSSE truth is consistent with the same `S/H/A` forward semantics used by the assimilation.
3. Test whether `sum` regional-state semantics are causing the sign/direction mismatch by running one controlled `mean-state` experiment if the diagnostics support it.

## Non-Goals

- Do not change the hourly-native response source path.
- Do not tune `B_scale`, `R`, localization, or optimizer settings in this phase.
- Do not continue state-dimension or 1h-observation experiments until the update-direction issue is explained.
- Do not treat plotting products as the source of truth for operator diagnostics.

## Diagnostic 1: Operator Sign and Sensitivity

Use the actual runtime observation operator for the redesigned OSSE baseline:

- hourly native response source
- current region-shape operator `S`
- observation-space aggregation `A`

For each region, compute the response of a positive regional flux perturbation to `YC` and `HXW`.

Outputs:

- `results/redesigned_osse_region_operator_sign_diagnostics.json`
- `results/redesigned_osse_region_operator_sign_vs_increment.png`

Required fields:

- region id
- station-level mean sensitivity
- combined sensitivity norm
- sign of `true - prior` regional monthly increment
- sign of `post - prior` regional monthly increment
- sign agreement flags:
  - operator vs truth increment
  - operator vs posterior increment
  - posterior increment vs truth increment

Interpretation:

- If operator response and truth increment imply the same direction but posterior increments point opposite, prioritize state semantics or cost-function direction.
- If key truth-increment regions have weak or opposite operator response, prioritize observability and region design.

## Diagnostic 2: Truth Projection Consistency

Project the redesigned truth flux into the current regional state space using the same state semantics and region-shape operator used by assimilation.

Then recompute synthetic observations through the assimilation forward path:

`y_true_projected = A H S z_true_projected`

Compare against the generated synthetic observations:

`y_true_full`

Outputs:

- `results/redesigned_osse_truth_projection_diagnostics.json`
- `results/redesigned_osse_truth_projection_timeseries.png`

Required metrics:

- RMSE and correlation for all observations
- station-level RMSE and correlation
- cycle-level RMSE distribution
- mean bias

Interpretation:

- If projected truth observations match the synthetic observations closely, the state/S space is adequate and the sign issue is likely in state semantics or optimization weighting.
- If projected truth observations differ substantially, the OSSE truth contains structures that the assimilation state cannot represent, and posterior compensation directions may be expected.

## Controlled Experiment: Mean-State Semantics

Run this only after the two diagnostics above are available.

Create one controlled comparison from the current redesigned OSSE baseline:

- Keep hourly-native response.
- Keep redesigned truth and synthetic observations.
- Keep `40x15` state dimension.
- Keep current `B` and `R` parameters.
- Change regional flux semantics to mean-state:
  - `flux_aggregation_method: mean`
  - `flux_redistribution_method: mean`
  - `S` expansion preserves regional mean flux semantics.

Suggested config:

`config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml`

Suggested result:

`results/redesigned_osse_meanstate_comparison.json`

Success signal:

- Posterior regional monthly increment no longer systematically points opposite to the truth increment.
- Monthly flux RMSE moves toward or below the prior RMSE without destroying observation fit.

Failure signal:

- Posterior regional monthly increment remains opposite to the truth increment.
- Observation fit remains strong but flux structure remains degraded.

In that case, shift focus to `B/R` and observability rather than state semantics.

## Validation

The implementation should add targeted tests for:

- operator sign diagnostic output schema
- truth projection diagnostic output schema
- mean-state config validation if that experiment is implemented

The diagnostics should be executable without rerunning the full assimilation. The `mean-state` experiment requires a full rerun.

## Open Risks

- Current `post_flux_monthly_reg.nc` and prior/true regional products do not all share the same shape semantics, so diagnostic scripts should compute regional prior/true consistently from the configured state path rather than blindly comparing existing `*_reg.nc` files.
- The `mean-state` experiment may require careful handling of the raw-observation `S` expansion because the current default regional state is sum-preserving.
- If the projection diagnostic shows large representability error, a mean-state rerun may not be informative enough by itself.
