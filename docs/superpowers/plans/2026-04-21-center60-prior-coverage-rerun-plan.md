# Center60 Prior-Coverage Rerun Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible workflow that derives a prior-coverage-cropped `grid3` experiment from `center60 s500_b4`, reruns the assimilation, and outputs comparable plots and summary artifacts.

**Architecture:** Add one focused orchestration script under `scripts/` that computes prior coverage, writes a cropped grid plus matching region map and derived config, then launches the existing inversion pipeline. Keep scientific logic in existing modules; only extend utility/test coverage where the new cropped-grid workflow needs explicit validation.

**Tech Stack:** Python, `xarray`, `numpy`, YAML/JSON config files, existing `src/run_inversion.py`, current plotting/post-process pipeline.

---

### Task 1: Add Coverage-Derivation and Cropped-Grid Validation

**Files:**
- Create: `tests/test_scripts/test_run_center60_prior_coverage.py`
- Create: `scripts/run_center60_prior_coverage.py`

- [ ] **Step 1: Write the failing test for prior coverage bounds extraction**

```python
def test_compute_prior_valid_bounds_returns_expected_extent():
    prior = xr.Dataset(
        {"NEE": (["time", "lat", "lon"], np.array([
            [[np.nan, 1.0], [2.0, np.nan]],
            [[np.nan, 3.0], [4.0, np.nan]],
        ]))},
        coords={"time": [0, 1], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    bounds = compute_prior_valid_bounds(prior["NEE"])

    assert bounds == {
        "lat_min": 10.0,
        "lat_max": 20.0,
        "lon_min": 100.0,
        "lon_max": 200.0,
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_compute_prior_valid_bounds_returns_expected_extent -q`

Expected: `FAIL` with `NameError` or import failure because `compute_prior_valid_bounds` does not exist yet.

- [ ] **Step 3: Write minimal implementation for bound extraction**

```python
def compute_prior_valid_bounds(prior_nee: xr.DataArray) -> dict:
    valid_mask = np.isfinite(prior_nee.values).any(axis=0)
    lat_idx = np.where(valid_mask.any(axis=1))[0]
    lon_idx = np.where(valid_mask.any(axis=0))[0]
    if len(lat_idx) == 0 or len(lon_idx) == 0:
        raise ValueError("Prior flux has no finite spatial support")
    return {
        "lat_min": float(prior_nee["lat"].values[lat_idx[0]]),
        "lat_max": float(prior_nee["lat"].values[lat_idx[-1]]),
        "lon_min": float(prior_nee["lon"].values[lon_idx[0]]),
        "lon_max": float(prior_nee["lon"].values[lon_idx[-1]]),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_compute_prior_valid_bounds_returns_expected_extent -q`

Expected: `1 passed`

- [ ] **Step 5: Write the failing test for grid cropping**

```python
def test_crop_grid_to_bounds_keeps_only_land_cells_inside_prior_extent():
    grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=float)),
            "grididx": (["lat", "lon"], np.array([[0, 1], [2, np.nan]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
            "area": (["lat", "lon"], np.ones((2, 2), dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    cropped = crop_grid_to_prior_bounds(
        grid,
        {"lat_min": 9.0, "lat_max": 15.0, "lon_min": 90.0, "lon_max": 150.0},
    )

    assert int((cropped["land"].values == 1).sum()) == 1
    assert np.isfinite(cropped["grididx"].values).sum() == 1
```

- [ ] **Step 6: Run test to verify it fails**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_crop_grid_to_bounds_keeps_only_land_cells_inside_prior_extent -q`

Expected: `FAIL` because `crop_grid_to_prior_bounds` does not exist yet.

- [ ] **Step 7: Implement minimal cropped-grid helper**

```python
def crop_grid_to_prior_bounds(grid: xr.Dataset, bounds: dict) -> xr.Dataset:
    in_lat = (grid["lat"] >= bounds["lat_min"]) & (grid["lat"] <= bounds["lat_max"])
    in_lon = (grid["lon"] >= bounds["lon_min"]) & (grid["lon"] <= bounds["lon_max"])
    cropped = grid.sel(lat=in_lat, lon=in_lon).copy()
    if "land" in cropped:
        outside_land = cropped["land"].values != 1
        if "grididx" in cropped:
            cropped["grididx"].values[outside_land] = np.nan
        if "regidx" in cropped:
            cropped["regidx"].values[outside_land] = np.nan
    return cropped
```

- [ ] **Step 8: Run targeted tests**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py -q`

Expected: all Task 1 tests pass.

- [ ] **Step 9: Commit**

```bash
git add tests/test_scripts/test_run_center60_prior_coverage.py scripts/run_center60_prior_coverage.py
git commit -m "test: cover prior-coverage grid derivation"
```

### Task 2: Generate Cropped Region Map and Derived Config

**Files:**
- Modify: `scripts/run_center60_prior_coverage.py`
- Test: `tests/test_scripts/test_run_center60_prior_coverage.py`

- [ ] **Step 1: Write the failing test for cropped native-region map generation**

```python
def test_build_cropped_native_region_map_keeps_only_regions_present_in_cropped_grid():
    cropped_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    region_map = build_cropped_native_region_map(cropped_grid)

    assert region_map["n_regions"] == 2
    assert region_map["index_space"] == "native_region"
    assert sorted(region_map["region_map"].keys()) == ["0", "1"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_build_cropped_native_region_map_keeps_only_regions_present_in_cropped_grid -q`

Expected: `FAIL` because `build_cropped_native_region_map` does not exist yet.

- [ ] **Step 3: Implement the native-region subset builder**

```python
def build_cropped_native_region_map(cropped_grid: xr.Dataset) -> dict:
    regidx = cropped_grid["regidx"].values
    land = cropped_grid["land"].values == 1
    native_ids = sorted(np.unique(regidx[land & ~np.isnan(regidx)]).astype(int).tolist())
    region_map = {str(i): [int(native_id)] for i, native_id in enumerate(native_ids)}
    return {
        "n_regions": len(native_ids),
        "index_space": "native_region",
        "source_grid_file": "grid3_prior_coverage.nc",
        "native_regions": native_ids,
        "region_map": region_map,
    }
```

- [ ] **Step 4: Write the failing test for derived config creation**

```python
def test_build_priorcov_config_updates_only_target_grid_artifacts():
    base = {
        "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
        "grid_file": "grid3_new_regions_smooth.nc",
        "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
        "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
        "n_regions": 47,
        "B_scale_static": 1.2e-07,
    }

    derived = build_priorcov_config(base, "grid3_prior_coverage.nc", "input_dir/grid/region_map_grid3_prior_coverage_native12.json", 12)

    assert derived["name"].endswith("_priorcov")
    assert derived["grid_file"] == "grid3_prior_coverage.nc"
    assert derived["prior_flux_grid_file"] == "grid3_prior_coverage.nc"
    assert derived["region_map_file"].endswith("region_map_grid3_prior_coverage_native12.json")
    assert derived["n_regions"] == 12
    assert derived["B_scale_static"] == base["B_scale_static"]
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_build_priorcov_config_updates_only_target_grid_artifacts -q`

Expected: `FAIL` because `build_priorcov_config` does not exist yet.

- [ ] **Step 6: Implement config derivation**

```python
def build_priorcov_config(base_config: dict, grid_file: str, region_map_file: str, n_regions: int) -> dict:
    derived = dict(base_config)
    derived["name"] = f"{base_config['name']}_priorcov"
    derived["grid_file"] = grid_file
    derived["prior_flux_grid_file"] = grid_file
    derived["region_map_file"] = region_map_file
    derived["n_regions"] = int(n_regions)
    return derived
```

- [ ] **Step 7: Run focused tests**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py -q`

Expected: all tests for region-map and config derivation pass.

- [ ] **Step 8: Commit**

```bash
git add tests/test_scripts/test_run_center60_prior_coverage.py scripts/run_center60_prior_coverage.py
git commit -m "feat: derive prior-coverage config and region map"
```

### Task 3: Wire the Script to the Existing Run Pipeline

**Files:**
- Modify: `scripts/run_center60_prior_coverage.py`
- Test: `tests/test_scripts/test_run_center60_prior_coverage.py`
- Check reference: `src/run_inversion.py`

- [ ] **Step 1: Write the failing test for command assembly / orchestration**

```python
def test_build_run_command_points_to_derived_config():
    command = build_run_command("config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml")
    assert command == [
        "python",
        "src/run_inversion.py",
        "-c",
        "config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml",
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py::test_build_run_command_points_to_derived_config -q`

Expected: `FAIL` because `build_run_command` does not exist yet.

- [ ] **Step 3: Implement orchestration helpers**

```python
def build_run_command(config_path: str) -> list[str]:
    return ["python", "src/run_inversion.py", "-c", config_path]


def main():
    base_config_path = Path("config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml")
    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    prior = xr.open_dataset(base_config["prior_flux"])
    grid = xr.open_dataset(Path(base_config["input_dir"]) / "grid" / base_config["grid_file"])

    bounds = compute_prior_valid_bounds(prior["NEE"])
    cropped_grid = crop_grid_to_prior_bounds(grid, bounds)
    region_map_payload = build_cropped_native_region_map(cropped_grid)
    derived = build_priorcov_config(
        base_config,
        "grid3_prior_coverage.nc",
        f"input_dir/grid/region_map_grid3_prior_coverage_native{region_map_payload['n_regions']}.json",
        region_map_payload["n_regions"],
    )

    write_outputs(cropped_grid, region_map_payload, derived)
    subprocess.run(build_run_command("config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"), check=True)
```

- [ ] **Step 4: Add file-writing helper and rerunnable behavior**

```python
def write_outputs(cropped_grid: xr.Dataset, region_map_payload: dict, derived_config: dict) -> None:
    cropped_grid.to_netcdf("input_dir/grid/grid3_prior_coverage.nc")
    Path("input_dir/grid/region_map_grid3_prior_coverage_native%d.json" % region_map_payload["n_regions"]).write_text(
        json.dumps(region_map_payload, indent=2),
        encoding="utf-8",
    )
    Path("config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml").write_text(
        yaml.safe_dump(derived_config, sort_keys=False),
        encoding="utf-8",
    )
```

- [ ] **Step 5: Run the focused test file**

Run: `python -m pytest tests/test_scripts/test_run_center60_prior_coverage.py -q`

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add tests/test_scripts/test_run_center60_prior_coverage.py scripts/run_center60_prior_coverage.py
git commit -m "feat: add prior-coverage rerun script"
```

### Task 4: Execute the Derived Experiment and Verify Shared Support

**Files:**
- Modify: `scripts/run_center60_prior_coverage.py` if execution fixes are needed
- Create: `results/runtime_monthly_rmse_comparison_priorcov.json` (generated artifact, not committed unless requested)
- Check outputs under: `results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08/`

- [ ] **Step 1: Run the prior-coverage rerun script**

Run: `python scripts/run_center60_prior_coverage.py`

Expected:
- cropped grid written to `input_dir/grid/grid3_prior_coverage.nc`
- region map written to `input_dir/grid/region_map_grid3_prior_coverage_native<N>.json`
- derived config written to `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml`
- inversion run starts and finishes through plotting

- [ ] **Step 2: Verify prior/posterior monthly lat/lon shared support**

Run:

```bash
@'
import xarray as xr, numpy as np
from pathlib import Path
base = Path(r'E:/CARBON-NZ/results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08')
prior = xr.open_dataset(base/'prior_flux_monthly_lat_lon.nc')['NEE'].values
post = xr.open_dataset(base/'post_flux_monthly_lat_lon.nc')['NEE'].values
print('prior finite', int(np.isfinite(prior).sum()))
print('post finite', int(np.isfinite(post).sum()))
print('support match', np.array_equal(np.isfinite(prior), np.isfinite(post)))
'@ | python -
```

Expected:
- finite counts are equal
- `support match True`

- [ ] **Step 3: Verify plots exist**

Run:

```bash
Get-Item `
  'E:\CARBON-NZ\results\cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08\plots\00_common\flux_maps\prior_flux_monthly.png', `
  'E:\CARBON-NZ\results\cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08\plots\00_common\flux_maps\post_flux_monthly.png', `
  'E:\CARBON-NZ\results\cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08\plots\00_common\flux_maps\analysis_increment_monthly.png'
```

Expected: all three files exist with non-zero size.

- [ ] **Step 4: Recompute RMSE summary for comparison**

Run:

```bash
python scripts/recompute_fourdenvar_runtime_monthly_rmse.py `
  --run-dir results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_2023_08 `
  --label center60_s500_b4 `
  --run-dir results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08 `
  --label center60_s500_b4_priorcov `
  --output results/runtime_monthly_rmse_comparison_priorcov.json
```

Expected: JSON written with both runs on the same scoring path.

- [ ] **Step 5: Summarize differences**

Record:
- prior finite-cell count
- posterior finite-cell count
- RMSE comparison
- qualitative map differences versus current `center60 s500_b4`

- [ ] **Step 6: Commit code-only fixes if any were needed during execution**

```bash
git add scripts/run_center60_prior_coverage.py tests/test_scripts/test_run_center60_prior_coverage.py
git commit -m "fix: stabilize prior-coverage rerun workflow"
```
