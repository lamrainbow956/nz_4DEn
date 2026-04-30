import sys
import shutil
import uuid
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_region_operator_sign import (
    _mean_region_flux,
    compute_sign_agreement,
    summarize_region_signs,
)


def _make_test_dir():
    path = REPO_ROOT / "tests" / "test_scripts" / f"_tmp_operator_sign_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_compute_sign_agreement_handles_zero_values():
    assert compute_sign_agreement(2.0, 5.0) is True
    assert compute_sign_agreement(-2.0, 5.0) is False
    assert compute_sign_agreement(0.0, 5.0) is False
    assert compute_sign_agreement(5.0, 0.0) is False


def test_compute_sign_agreement_treats_nan_as_neutral():
    assert compute_sign_agreement(np.nan, 5.0) is False
    assert compute_sign_agreement(5.0, np.nan) is False


def test_summarize_region_signs_returns_expected_schema():
    sensitivity = np.array([[2.0, -3.0], [1.0, -1.0], [1.0, -1.0]])
    truth_increment = np.array([0.5, -0.2])
    posterior_increment = np.array([-0.1, 0.3])

    summary = summarize_region_signs(sensitivity, truth_increment, posterior_increment)

    assert set(summary) == {
        "regions",
        "counts",
        "sign_match_fraction_truth_vs_posterior",
        "sign_match_fraction_sensitivity_vs_truth",
        "sign_match_fraction_sensitivity_vs_posterior",
    }
    assert summary["sign_match_fraction_truth_vs_posterior"] == 0.0
    assert summary["counts"] == {"regions": 2, "nonzero_truth_posterior_pairs": 2}

    first_region = summary["regions"][0]
    assert first_region["region"] == "region_0"
    assert first_region["truth_sign"] == 1
    assert first_region["posterior_sign"] == -1
    assert first_region["sensitivity_sign"] == 1
    assert first_region["truth_posterior_sign_match"] is False


def test_summarize_region_signs_prefers_columns_as_regions_for_square_operator():
    sensitivity = np.array([[2.0, -10.0], [1.0, -10.0]])
    truth_increment = np.array([0.5, -0.2])
    posterior_increment = np.array([0.1, -0.3])

    summary = summarize_region_signs(sensitivity, truth_increment, posterior_increment)

    assert summary["regions"][0]["sensitivity"] == 3.0
    assert summary["regions"][0]["sensitivity_sign"] == 1
    assert summary["regions"][1]["sensitivity"] == -20.0
    assert summary["regions"][1]["sensitivity_sign"] == -1


def test_mean_region_flux_averages_time_region_layout():
    root = _make_test_dir()
    try:
        path = root / "time_region.nc"
        dataset = xr.Dataset(
            {"NEE": (("time", "region"), np.array([[1.0, 2.0], [3.0, 6.0]]))},
            coords={"time": [0, 1], "region": [10, 11]},
        )
        dataset.to_netcdf(path)

        np.testing.assert_allclose(_mean_region_flux(path), np.array([2.0, 4.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_mean_region_flux_averages_region_time_layout():
    root = _make_test_dir()
    try:
        path = root / "region_time.nc"
        dataset = xr.Dataset(
            {"NEE": (("region", "time"), np.array([[1.0, 3.0], [2.0, 6.0]]))},
            coords={"region": [10, 11], "time": [0, 1]},
        )
        dataset.to_netcdf(path)

        np.testing.assert_allclose(_mean_region_flux(path), np.array([2.0, 4.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_mean_region_flux_aggregates_lat_lon_with_native_region_map():
    root = _make_test_dir()
    try:
        flux_path = root / "spatial_flux.nc"
        grid_dir = root / "grid"
        grid_dir.mkdir()
        grid_path = grid_dir / "grid.nc"
        region_map_path = root / "region_map.json"

        xr.Dataset(
            {
                "NEE": (
                    ("time", "lat", "lon"),
                    np.array(
                        [
                            [[1.0, 2.0], [10.0, 20.0]],
                            [[3.0, 4.0], [30.0, 40.0]],
                        ]
                    ),
                )
            },
            coords={"time": [0, 1], "lat": [1.0, 2.0], "lon": [10.0, 20.0]},
        ).to_netcdf(flux_path)

        xr.Dataset(
            {
                "regidx": (("lat", "lon"), np.array([[0.0, 1.0], [2.0, 3.0]])),
                "land": (("lat", "lon"), np.ones((2, 2), dtype=int)),
            },
            coords={"lat": [1.0, 2.0], "lon": [10.0, 20.0]},
        ).to_netcdf(grid_path)

        region_map_path.write_text(
            '{"index_space": "native_region", "region_map": {"0": [0, 1], "1": [2, 3]}}',
            encoding="utf-8",
        )

        config = {
            "input_dir": str(root),
            "grid_file": "grid.nc",
            "region_map_file": str(region_map_path),
            "flux_aggregation_method": "sum",
        }

        np.testing.assert_allclose(_mean_region_flux(flux_path, config), np.array([5.0, 50.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)
