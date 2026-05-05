# Adaptive Region Partitioning Tool Design

Date: 2026-05-05

## Purpose

Build a tool that helps generate adaptive, full-coverage regional state spaces for FourDEnVar and later real-data assimilation experiments.

The tool must not be OSSE-specific. OSSE data can be used to evaluate a proposed region design, but the default region-design logic must rely only on information that is available in real assimilation:

- dilution, footprint, or Jacobian-derived observation sensitivity
- prior flux magnitude
- prior flux temporal variability
- prior uncertainty or ensemble spread when available
- station and month coverage
- grid geometry and spatial connectivity

The main goal is to reduce weakly constrained degrees of freedom without freezing any prior-coverage area. High-information areas should receive fine state-space resolution; low-information areas should be merged into coarser but still adjustable state regions.

## Non-Goals

- Do not create an active-region design that removes regions from the optimization state.
- Do not use true flux or true-prior gap as a default partitioning input.
- Do not make the tool specific to HXW/YC or August 2023.
- Do not replace the assimilation code path in the first version.

## Modes

### `assimilation`

This is the default mode. It generates region partitions using only real-assimilation-available inputs.

Inputs may include:

- grid file
- native region map or native prior-coverage grid
- dilution, footprint, Jacobian, or hourly native response file
- prior flux file
- optional prior uncertainty or ensemble spread
- station list
- month list or time range

Outputs include a full-coverage adaptive `region_map` and diagnostics explaining the scoring and grouping.

### `osse-eval`

This mode evaluates a generated region map in an OSSE context. It may read true flux and calculate diagnostic metrics such as true-prior gap, posterior error reduction, or sign agreement.

`osse-eval` must not be required for region-map generation. Its purpose is validation, not default design.

## Region-Design Principle

The final region map must cover every native prior-coverage region.

High-information native regions may remain individual state regions:

```text
state region 0 = native region 3
state region 1 = native region 7
```

Low-information native regions should be merged into coarse state regions:

```text
state region 20 = native regions [13, 14, 15, 16, 17]
state region 21 = native regions [20, 21, 23, 24]
```

Every state region, including coarse regions, remains part of the optimization state. No area is fixed to prior simply because it is weakly observed in the current month.

## Recommended First-Version Algorithm

Use a `Score + Spatial Merge` design.

1. Load the native grid or current prior-coverage region definition.
2. Compute an information score for each native region.
3. Select the top `fine_regions` native regions as fine state regions.
4. Merge remaining native regions into `coarse_regions` spatially coherent groups.
5. Write a full-coverage adaptive region map.
6. Write score, grouping, and summary diagnostics.

This approach is simpler and more interpretable than graph clustering or recursive split/merge, while leaving room to add those methods later.

## Scoring

The default score should be a weighted normalized combination:

```text
score =
  w_sens * normalized_footprint_sensitivity
+ w_flux * normalized_abs_prior_flux
+ w_var  * normalized_prior_temporal_variability
+ w_unc  * normalized_prior_uncertainty
+ w_cov  * normalized_station_month_coverage
```

Initial default weights:

```yaml
w_sens: 0.45
w_flux: 0.25
w_var: 0.15
w_unc: 0.10
w_cov: 0.05
```

If an input is unavailable, its weight should be redistributed across available terms and the summary JSON should record the effective weights.

### Footprint Sensitivity

Sensitivity should be computed from hourly/native response or dilution whenever possible, avoiding temporally compressed Jacobians. For multiple stations or months, the first version should aggregate sensitivity using a robust mean:

```text
sensitivity(region) = mean_over_station_month(norm(H_region))
```

The tool should also retain per-station and per-month sensitivity diagnostics so future experiments can check whether a region is only important in a single period.

### Prior Flux Magnitude

Use the absolute prior flux magnitude after applying the same scaling convention used by assimilation. This avoids underestimating or overestimating the importance of regions because of inconsistent prior scaling.

### Prior Temporal Variability

Use temporal standard deviation or robust range of prior flux within the design period. Regions with stronger temporal variability should be less aggressively merged.

### Prior Uncertainty

If an uncertainty file or ensemble spread is available, include it in the score. If not, omit this term and document that uncertainty was unavailable.

### Coverage

Coverage should reward regions that are seen by multiple stations or multiple months. This helps avoid designing a region map that is too specific to one short OSSE window.

## Spatial Merge Strategy

The first version should merge low-score native regions into spatially coherent coarse groups.

Requirements:

- Prefer connected groups when adjacency information is available.
- Avoid groups smaller than `min_coarse_size` unless isolated by the grid.
- Avoid extremely large groups when possible.
- Preserve native regions with high flux magnitude even if footprint sensitivity is low.

Recommended first-version method:

1. Build native-region centroids from grid latitude and longitude.
2. Build an adjacency graph using grid-cell neighbor relationships or centroid distance fallback.
3. Sort low-score regions by score and spatial location.
4. Grow coarse groups from low-score seed regions using nearest connected neighbors until target group sizes are reached.
5. Assign any leftovers to the nearest compatible coarse group.

This is intentionally conservative. More sophisticated graph clustering can be added after the output format and diagnostics are stable.

## Default Parameters

Initial defaults for grid3 prior-coverage experiments:

```yaml
fine_regions: 20
coarse_regions: 8
min_coarse_size: 2
max_coarse_size: null
require_spatial_connectivity: true
mode: assimilation
```

This should produce roughly 28 state regions while preserving full spatial coverage.

The tool should allow these parameters to be configured from CLI flags or a YAML config.

## CLI

Proposed command:

```powershell
python scripts/build_adaptive_region_map.py `
  --config config/experiments/<base_config>.yml `
  --tag grid3_adaptive_f20_c8 `
  --fine-regions 20 `
  --coarse-regions 8 `
  --mode assimilation
```

Optional OSSE evaluation:

```powershell
python scripts/build_adaptive_region_map.py `
  --config config/experiments/<base_config>.yml `
  --tag grid3_adaptive_f20_c8 `
  --fine-regions 20 `
  --coarse-regions 8 `
  --mode osse-eval `
  --true-flux-path E:/CARBON-NZ/input_dir/priors/priors/land/Biome_CenW/true_flux_osse_v2.nc
```

## Outputs

The first version should write:

```text
input_dir/grid/region_map_grid3_adaptive_<tag>.json
results/region_design/<tag>/region_scores.csv
results/region_design/<tag>/region_groups.csv
results/region_design/<tag>/region_design_summary.json
results/region_design/<tag>/plots/region_score_map.png
results/region_design/<tag>/plots/adaptive_region_map.png
```

The region map should follow the existing custom region-map format:

```json
{
  "n_regions": 28,
  "index_space": "native_region",
  "source_grid_file": "grid3_prior_coverage.nc",
  "region_map": {
    "0": [3],
    "1": [7],
    "20": [13, 14, 15, 16, 17]
  }
}
```

The summary JSON should include:

- input files
- mode
- effective weights
- number of fine and coarse regions
- selected fine native regions
- coarse group definitions
- score distributions
- warnings about missing optional inputs
- reproducibility metadata

## Testing

Unit tests should cover:

- score normalization and weight redistribution when inputs are missing
- deterministic fine-region selection
- full native-region coverage with no duplicates or missing regions
- coarse grouping respects minimum size where possible
- output region-map schema
- OSSE-only inputs are rejected or ignored in `assimilation` mode

Integration tests should use small synthetic grids and synthetic footprints rather than full CARBON-NZ data.

## Success Criteria

The first implementation is successful if it can:

- generate a full-coverage adaptive region map from the current grid3 baseline config
- produce deterministic outputs for fixed inputs
- keep all native prior-coverage regions adjustable
- explain why each region was fine or coarse through score diagnostics
- support OSSE evaluation without making true flux part of the default design logic

## Expected Follow-Up

After the first version is working, evaluate at least these designs against the current full-state `s050 + B-scale 2x` baseline:

```text
fine20 + coarse8
fine20 + coarse12
fine25 + coarse8
```

The preferred design should be selected based on concentration RMSE, flux-direction metrics, sign-match fraction, and robustness across months or stations when those inputs are available.
