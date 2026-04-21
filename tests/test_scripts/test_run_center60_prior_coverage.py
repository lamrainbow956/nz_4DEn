from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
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
