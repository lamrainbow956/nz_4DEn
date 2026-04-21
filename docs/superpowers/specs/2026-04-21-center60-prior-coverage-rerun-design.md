# Center60 Prior-Coverage Rerun Design

## Goal

Create a new experiment variant derived from `center60 s500_b4` where the target grid domain is cropped to the actual spatial coverage of the prior flux product, then rerun the full assimilation and produce standard plots.

This is intended to remove the current domain mismatch where:

- prior flux only has valid values over the prior product's native coverage
- posterior flux is distributed over the larger `grid3` target domain
- prior and posterior flux maps therefore do not share the same spatial support

## Baseline

Base configuration:

- `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml`

Scientific settings inherited unchanged:

- `B_spatial_corr_len = 500 km`
- `B_scale_static = 1.2e-07`
- `B_scale_flow = 6.0e-08`
- station set remains `HXW` and `YC`
- cycling, regional aggregation, and current `center60` setup remain enabled unless required by the cropped grid definition

## Cropping Rule

Use strict prior coverage.

Definition:

- Load the prior flux file referenced by the base config
- Determine the actual valid lat/lon extent from cells with finite prior values
- Crop the target `grid3` domain to only land cells whose coordinates fall within that prior-valid lat/lon range

For the current prior source this is expected to be approximately:

- latitude: `29.10` to `31.92`
- longitude: `118.24` to `122.71`

The cropped domain is defined by this prior coverage, not by the current posterior support and not by a looser bounding box beyond finite prior coverage.

## Outputs

The implementation should produce:

1. A cropped grid file derived from `grid3_new_regions_smooth.nc`
2. A matching regional map file for the cropped domain
3. A derived config copied from the `center60 s500_b4` baseline
4. A script that performs the crop/config generation and then launches the run
5. Standard post-processing and plotting outputs for the new run

Suggested names:

- grid: `input_dir/grid/grid3_prior_coverage.nc`
- region map: `input_dir/grid/region_map_grid3_prior_coverage_native<N>.json`
- config: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml`
- run name suffix: `_priorcov`

## Script Behavior

The new script should:

1. Read the base config
2. Inspect the configured prior flux file and compute the valid spatial extent
3. Crop `grid3` to that extent while preserving required variables used by regional aggregation and post-processing
4. Build a matching native-region subset map for the cropped grid
5. Write a derived config with updated:
   - `name`
   - `grid_file`
   - `prior_flux_grid_file`
   - `region_map_file`
   - `n_regions`
6. Launch the normal run entrypoint for that derived config
7. Run post-processing and plotting so the new result directory contains the standard common plots

The script must be rerunnable. If output files already exist, it may overwrite the generated grid/config/map artifacts for the derived experiment.

## Data Semantics

The new experiment should keep the existing flux semantics unchanged:

- regional state values remain regional mean fluxes
- redistribution from regions back to land cells must preserve regional mean semantics
- prior and posterior map products for the new run must use the same cropped target domain

This design does not change the scientific interpretation of `center60 s500_b4`; it only changes the spatial domain to ensure fair prior/posterior comparison on a shared support.

## Verification

Minimum acceptance checks:

1. The derived run completes through post-processing and plotting
2. `prior_flux_monthly_lat_lon.nc` and `post_flux_monthly_lat_lon.nc` exist
3. Prior and posterior monthly lat/lon files have the same finite spatial support
4. Flux map PNGs are written for the new run
5. The result can be compared numerically against the existing `center60 s500_b4` baseline

Useful reporting outputs:

- finite-cell count for prior monthly lat/lon
- finite-cell count for posterior monthly lat/lon
- RMSE summary using the existing runtime-monthly comparison method

## Non-Goals

This task does not:

- redefine the `s500_b4` scientific tuning
- alter observation filtering
- redesign regions beyond what is strictly required by cropping to prior coverage
- solve the broader question of whether prior should be extrapolated outside its native coverage

## Risks

1. The cropped grid may remove some native regions only partially represented in the original `center60` subset.
2. A smaller domain may change the effective observation constraint balance, so results are not expected to match current `center60 s500_b4` numerically.
3. Existing plotting and post-processing code may assume the original grid size in places not yet exercised by the current tests.

## Recommended Implementation Order

1. Add a script that generates the cropped grid and derived config without running assimilation
2. Add focused validation for the cropped grid and generated region map
3. Invoke the existing run pipeline with the derived config
4. Verify shared prior/posterior spatial support in the new outputs
5. Summarize numerical and visual differences against the current `center60 s500_b4` run
