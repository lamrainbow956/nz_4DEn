from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import xarray as xr


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_center60_prior_coverage.py"
REAL_GRID_PATH = REPO_ROOT / "input_dir" / "grid" / "grid3_new_regions_smooth.nc"


def _load_module():
    spec = spec_from_file_location("run_center60_prior_coverage", SCRIPT_PATH)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compute_prior_valid_bounds_returns_expected_extent():
    module = _load_module()
    prior = xr.Dataset(
        {
            "NEE": (
                ["time", "lat", "lon"],
                np.array(
                    [
                        [[np.nan, 1.0], [2.0, np.nan]],
                        [[np.nan, 3.0], [4.0, np.nan]],
                    ]
                ),
            )
        },
        coords={"time": [0, 1], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    bounds = module.compute_prior_valid_bounds(prior["NEE"])

    assert bounds == {
        "lat_min": 10.0,
        "lat_max": 20.0,
        "lon_min": 100.0,
        "lon_max": 200.0,
    }


def test_compute_prior_valid_bounds_supports_nonstandard_spatial_dim_order():
    module = _load_module()
    prior = xr.DataArray(
        np.array(
            [
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
            ]
        ),
        dims=("lon", "time", "lat"),
        coords={"time": [0, 1, 2], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    bounds = module.compute_prior_valid_bounds(prior)

    assert bounds == {
        "lat_min": 10.0,
        "lat_max": 20.0,
        "lon_min": 100.0,
        "lon_max": 200.0,
    }


def test_compute_prior_valid_bounds_raises_for_no_finite_spatial_support():
    module = _load_module()
    prior = xr.DataArray(
        np.full((2, 2, 2), np.nan),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    with pytest.raises(ValueError, match="no finite spatial support"):
        module.compute_prior_valid_bounds(prior)


def test_crop_grid_to_prior_bounds_keeps_only_land_cells_inside_prior_extent():
    module = _load_module()
    grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=np.int64)),
            "grididx": (["lat", "lon"], np.array([[0, 1], [2, 3]], dtype=np.int64)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, 2]], dtype=np.int64)),
            "area": (["lat", "lon"], np.ones((2, 2), dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    cropped = module.crop_grid_to_prior_bounds(
        grid,
        {"lat_min": 9.0, "lat_max": 21.0, "lon_min": 90.0, "lon_max": 210.0},
    )

    assert int((cropped["land"].values == 1).sum()) == 3
    assert cropped["grididx"].dtype.kind == "f"
    assert cropped["regidx"].dtype.kind == "f"
    assert np.isnan(cropped["grididx"].values[1, 1])
    assert np.isnan(cropped["regidx"].values[1, 1])


def test_real_grid_index_variables_are_integer_typed():
    with xr.open_dataset(REAL_GRID_PATH) as ds:
        assert ds["grididx"].dtype == np.int64
        assert ds["regidx"].dtype == np.int64


def test_build_cropped_native_region_map_keeps_only_regions_present_in_cropped_grid():
    module = _load_module()
    cropped_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    region_map = module.build_cropped_native_region_map(
        cropped_grid, "grid3_prior_coverage.nc"
    )

    assert region_map["n_regions"] == 2
    assert region_map["index_space"] == "native_region"
    assert region_map["source_grid_file"] == "grid3_prior_coverage.nc"
    assert region_map["native_regions"] == [0, 1]
    assert region_map["region_map"] == {"0": [0], "1": [1]}


def test_build_cropped_native_region_map_returns_empty_payload_when_no_land_regions_present():
    module = _load_module()
    cropped_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[0, 0], [0, 0]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    region_map = module.build_cropped_native_region_map(
        cropped_grid, "grid3_prior_coverage.nc"
    )

    assert region_map == {
        "n_regions": 0,
        "index_space": "native_region",
        "source_grid_file": "grid3_prior_coverage.nc",
        "native_regions": [],
        "region_map": {},
    }


def test_build_priorcov_config_updates_only_target_grid_artifacts():
    module = _load_module()
    base = {
        "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
        "grid_file": "grid3_new_regions_smooth.nc",
        "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
        "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
        "n_regions": 47,
        "B_scale_static": 1.2e-07,
    }

    derived = module.build_priorcov_config(
        base,
        "grid3_prior_coverage.nc",
        "input_dir/grid/region_map_grid3_prior_coverage_native12.json",
        12,
    )

    assert derived["name"].endswith("_priorcov")
    assert derived["grid_file"] == "grid3_prior_coverage.nc"
    assert derived["prior_flux_grid_file"] == "grid3_prior_coverage.nc"
    assert derived["region_map_file"].endswith(
        "region_map_grid3_prior_coverage_native12.json"
    )
    assert derived["n_regions"] == 12
    assert derived["B_scale_static"] == base["B_scale_static"]
