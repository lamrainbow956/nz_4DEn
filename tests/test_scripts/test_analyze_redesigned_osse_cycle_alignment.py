import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_redesigned_osse_cycle_alignment import (
    compute_cycle_alignment_from_fluxes,
    compute_cycle_alignment_metrics,
    regionalize_flux,
    summarize_alignment,
)


def test_compute_cycle_alignment_metrics_reports_observation_and_flux_direction():
    y_obs = np.array([1.0, 3.0])
    y_prior = np.array([0.0, 4.0])
    y_post = np.array([0.5, 3.5])
    truth_increment = np.array([1.0, -2.0, 0.0])
    posterior_increment = np.array([2.0, 1.0, 5.0])

    metrics = compute_cycle_alignment_metrics(y_obs, y_prior, y_post, truth_increment, posterior_increment)

    assert metrics["obs_prior_rmse"] == 1.0
    assert metrics["obs_post_rmse"] == 0.5
    assert metrics["obs_rmse_improvement"] == 0.5
    assert metrics["flux_cosine"] == 0.0
    assert metrics["flux_sign_match_fraction"] == 0.5
    assert metrics["n_flux_pairs"] == 2


def test_compute_cycle_alignment_from_fluxes_uses_runtime_prior():
    y_obs = np.array([1.0])
    y_prior = np.array([0.0])
    y_post = np.array([0.5])
    runtime_prior = np.array([[1.0, 1.0]])
    truth = np.array([[2.0, 1.0]])
    posterior = np.array([[1.5, 1.0]])

    metrics = compute_cycle_alignment_from_fluxes(
        y_obs,
        y_prior,
        y_post,
        runtime_prior,
        truth,
        posterior,
    )

    assert metrics["flux_cosine"] == 1.0
    assert metrics["flux_sign_match_fraction"] == 1.0


def test_summarize_alignment_counts_good_obs_bad_flux_cycles():
    cycles = [
        {"obs_rmse_improvement": 1.0, "flux_cosine": -0.5},
        {"obs_rmse_improvement": 0.5, "flux_cosine": 0.2},
        {"obs_rmse_improvement": -0.1, "flux_cosine": -0.9},
    ]

    summary = summarize_alignment(cycles)

    assert summary["n_cycles"] == 3
    assert summary["n_obs_improved_flux_negative"] == 1
    assert summary["fraction_obs_improved_flux_negative"] == 1.0 / 3.0


def test_regionalize_flux_aggregates_lat_lon_to_configured_regions():
    import xarray as xr

    flux = xr.DataArray(
        np.array(
            [
                [[1.0, 2.0], [10.0, 20.0]],
                [[3.0, 4.0], [30.0, 40.0]],
            ]
        ),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": [1.0, 2.0], "lon": [10.0, 20.0]},
    )
    grid = xr.Dataset(
        {
            "regidx": (("lat", "lon"), np.array([[0.0, 1.0], [2.0, 3.0]])),
            "land": (("lat", "lon"), np.ones((2, 2), dtype=int)),
        },
        coords={"lat": [1.0, 2.0], "lon": [10.0, 20.0]},
    )
    config = {
        "region_map": {0: [0, 1], 1: [2, 3]},
        "flux_aggregation_method": "sum",
    }

    regional = regionalize_flux(flux, config, grid)

    assert regional.dims == ("time", "grid")
    np.testing.assert_allclose(regional.values, np.array([[3.0, 30.0], [7.0, 70.0]]))
