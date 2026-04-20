# FourDEnVar Physical B Spatial Correlation Baseline Design

**Date:** 2026-04-20
**Status:** Draft approved in chat, written for review

## Goal

Define a physically interpretable baseline for `B_spatial_corr_len` in the grid3 small-OSSE FourDEnVar experiments, while explicitly separating that choice from later `B_scale` tuning.

This design resolves a recurring ambiguity in the current tuning history:

- `700-1000 km` produced the best RMSE improvements in the existing scans
- but those values are weakly supported physically and behave more like domain-scale regularization
- `200-500 km` is the preferred range for a physically defensible default baseline

## Decision Summary

The project will adopt the following interpretation and baseline policy:

- Recommended physical baseline: `B_spatial_corr_len = 500 km`
- Conservative physical reference: `B_spatial_corr_len = 300 km`
- Secondary physical reference: `B_spatial_corr_len = 200 km`
- Empirical-only range: `700-1000 km`
- Default recommendation set excludes `700 km` and `1000 km`

This means `500 km` is not treated as a universal truth. It is treated as the best current baseline within the physically interpretable range already explored.

## Why 500 km

Existing scan results show monotonic RMSE improvement as `B_spatial_corr_len` increases:

- `200 km`: `+5.67%`
- `300 km`: `+7.09%`
- `500 km`: `+8.64%`
- `700 km`: `+9.29%`
- `1000 km`: `+9.53%`

The numerical gain from `500 km` to `1000 km` is real but modest relative to the conceptual cost. Once correlation lengths approach domain scale, the parameter stops looking like a prior error correlation and starts acting like broad smoothing. The design therefore selects the best-performing point inside the physically acceptable range rather than the best-performing point overall.

## Parameter Policy

### 1. Spatial Correlation Length

The project will define two classes of `B_spatial_corr_len` values:

- Physical baseline range: `200-500 km`
- Empirical regularization range: `700-1000 km`

Interpretation rules:

- Values in `200-500 km` may be used as default scientific baselines
- Values in `700-1000 km` may be used for comparison or stress testing
- Values in `700-1000 km` must not be presented as the default physically motivated prior

### 2. B Scale

`B_scale_static = 3.0e-08` and `B_scale_flow = 1.5e-08` remain a separate tuning axis.

For the current phase, they are held fixed while selecting the physical baseline for `B_spatial_corr_len`.

Only after the spatial baseline is chosen should `B_scale` be tuned again, using a local scan such as:

- `1x`
- `2x`
- `4x`

`8x` remains an optional upper-bound stress test, not a default recommended point.

## Recommended Baselines

### Recommended Working Baseline

Use:

```yaml
B_spatial_corr: true
B_spatial_corr_len: 500.0
B_temporal_corr_len: 6.0
B_scale_static: 3.0e-08
B_scale_flow: 1.5e-08
```

Rationale:

- best RMSE performance inside the accepted physical range
- still interpretable as a regional-scale prior correlation
- avoids relying on clearly domain-scale smoothing

### Conservative Reference Baseline

Use:

```yaml
B_spatial_corr: true
B_spatial_corr_len: 300.0
B_temporal_corr_len: 6.0
B_scale_static: 3.0e-08
B_scale_flow: 1.5e-08
```

Rationale:

- easier physical justification
- weaker smoothing
- intended as a fallback baseline if later fixes narrow the performance gap between `300 km` and `500 km`

## Configuration Conventions

To keep future experiments readable, configs and result folders should distinguish physical baselines from empirical comparisons.

Recommended naming:

- `physbase_s300`
- `physbase_s500`
- `empirical_s700`
- `empirical_s1000`

If full config filenames are created or renamed, they should preserve the current experiment family naming while making this distinction explicit.

Example:

- `config_fourdenvar_grid3_small_osse_2023_08_physbase_s500.yml`
- `config_fourdenvar_grid3_small_osse_2023_08_physbase_s300.yml`
- `config_fourdenvar_grid3_small_osse_2023_08_empirical_s1000.yml`

## Evaluation Rules

The spatial baseline must not be chosen using RMSE alone. Evaluation should use layered criteria.

### Hard Constraints

- candidate must lie in the `200-500 km` physical range
- candidate must be documented as prior error correlation, not generic smoothing
- default recommendations must exclude `700-1000 km`

### Primary Criterion

- `posterior_rmse < prior_rmse`
- among `200/300/500 km`, prefer the best RMSE performer

Decision rule:

- if `500 km` is clearly better than `300 km`, keep `500 km`
- if later fixes reduce the gap to negligible levels, prefer `300 km`

### Secondary Criteria

- avoid obvious over-smoothing
- avoid excessive long-range coupling that blurs physically distinct regions
- re-check the choice after major structural fixes such as balanced regions, region-scaled B, or redistribution changes

## Execution Sequence

Future optimization work should proceed in this order:

1. Fix `B_scale` at the current shared values
2. Use `200/300/500 km` to define the physical spatial baseline
3. Freeze the chosen spatial baseline
4. Tune `B_scale` locally on top of that baseline
5. Compare structural methods such as balanced regions or region-scaled B against the same baseline

This sequence prevents mixed conclusions from simultaneous tuning of correlation length and covariance magnitude.

## Documentation Rules

Future docs should use consistent wording:

- `200-500 km`: physically interpretable range
- `700-1000 km`: empirical regularization range

When `700-1000 km` results are shown, they should be labeled as comparison-only and not promoted as the default physical prior.

## Expected Follow-Up

After this design is accepted, the next planning phase should produce:

- a short implementation plan to formalize the baseline naming and recommended configs
- a follow-up experiment plan for `B_scale` tuning on top of `s500`
- an update path for existing summary docs so they stop implying `1000 km` is the preferred default

## Final Recommendation

At the current stage of the project:

- adopt `500 km` as the recommended physical working baseline
- keep `300 km` as the conservative fallback baseline
- treat `700 km` and `1000 km` as empirical upper-bound references only

This keeps the project aligned with physical interpretability while preserving the strongest current result inside the accepted range.
