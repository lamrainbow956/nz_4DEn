import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import post_process as post_process_module
from plotting.flux_maps import plot_analysis_increment_monthly
from post_process import post_process


def _make_regional_runtime(tmp_root: Path, biosynth_type: str = "None"):
    input_dir = tmp_root / "input"
    grid_dir = input_dir / "grid"
    grid_dir.mkdir(parents=True, exist_ok=True)

    output_dir = tmp_root / "results"
    run_dir = output_dir / "test_run"
    run_dir.mkdir(parents=True, exist_ok=True)

    default_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.ones((2, 2))),
        },
        coords={
            "lat": np.array([0.0, 2.0]),
            "lon": np.array([10.0, 40.0]),
        },
    )
    default_grid.to_netcdf(grid_dir / "grid.nc")

    land = np.array([[1, 1]], dtype=float)
    grididx = np.array([[0, 1]], dtype=float)
    regidx = np.array([[0, 1]], dtype=float)
    regional_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], land),
            "grididx": (["lat", "lon"], grididx),
            "regidx": (["lat", "lon"], regidx),
            "area": (["lat", "lon"], np.ones((1, 2))),
            "gridarea": (["grid"], np.ones(2)),
            "regarea": (["reg"], np.ones(2)),
        },
        coords={
            "lat": np.array([0.0]),
            "lon": np.array([10.0, 20.0]),
            "grid": np.arange(2),
            "reg": np.arange(2),
        },
    )
    regional_grid.to_netcdf(grid_dir / "regional_grid.nc")

    times = np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]")
    prior_flux = xr.Dataset(
        {"NEE": (["time", "grid"], np.array([[1.0, 10.0], [2.0, 20.0]]))},
        coords={"time": times, "grid": np.arange(2)},
    )
    prior_flux.to_netcdf(run_dir / "prior_flux.nc")

    posterior_flux = xr.Dataset(
        {"NEE": (["time", "grid"], np.array([[7.0, 70.0], [8.0, 80.0]]))},
        coords={"time": times, "grid": np.arange(2)},
    )
    posterior_flux.to_netcdf(run_dir / "post_flux_combined.nc")

    if biosynth_type != "None":
        true_flux = xr.Dataset(
            {"NEE": (["time", "grid"], np.array([[4.0, 40.0], [5.0, 50.0]]))},
            coords={"time": times, "grid": np.arange(2)},
        )
        true_flux.to_netcdf(run_dir / "true_flux.nc")

    config = {
        "input_dir": str(input_dir) + os.sep,
        "output_dir": str(output_dir) + os.sep,
        "name": "test_run",
        "biosynthType": biosynth_type,
        "obs_agg": "1h",
        "use_cycling": True,
        "use_regional_aggregation": True,
        "grid_file": "regional_grid.nc",
        "prior_flux_grid_file": "regional_grid.nc",
        "jacobian_file": "jacobian_test.nc",
        "n_regions": 2,
        "stations": ["YC", "HXW"],
    }

    return input_dir, output_dir, run_dir, config, times


def test_regional_cycling_post_process_derives_lat_lon_flux_outputs_for_plotting():
    tmp_root = Path.cwd() / "_codex_regional_latlon_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir = tmp_root / "input"
        grid_dir = input_dir / "grid"
        grid_dir.mkdir(parents=True, exist_ok=True)

        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run"
        run_dir.mkdir(parents=True, exist_ok=True)

        default_grid = xr.Dataset(
            {
                "land": (["lat", "lon"], np.ones((2, 2))),
            },
            coords={
                "lat": np.array([0.0, 2.0]),
                "lon": np.array([10.0, 40.0]),
            },
        )
        default_grid.to_netcdf(grid_dir / "grid.nc")

        land = np.array(
            [
                [1, 0, 1, 1],
                [0, 1, 1, 0],
                [1, 1, 0, 0],
            ],
            dtype=float,
        )
        grididx = np.array(
            [
                [0, np.nan, 1, 2],
                [np.nan, 3, 4, np.nan],
                [5, 6, np.nan, np.nan],
            ],
            dtype=float,
        )
        regidx = np.array(
            [
                [0, np.nan, 0, 1],
                [np.nan, 1, 1, np.nan],
                [2, 2, np.nan, np.nan],
            ],
            dtype=float,
        )
        regional_grid = xr.Dataset(
            {
                "land": (["lat", "lon"], land),
                "grididx": (["lat", "lon"], grididx),
                "regidx": (["lat", "lon"], regidx),
                "area": (["lat", "lon"], np.where(np.isnan(grididx), 0.0, 1.0)),
                "gridarea": (["grid"], np.ones(7)),
                "regarea": (["reg"], np.array([2.0, 3.0, 2.0])),
            },
            coords={
                "lat": np.array([0.0, 1.0, 2.0]),
                "lon": np.array([10.0, 20.0, 30.0, 40.0]),
                "grid": np.arange(7),
                "reg": np.arange(3),
            },
        )
        regional_grid.to_netcdf(grid_dir / "regional_grid.nc")

        prior_flux = xr.Dataset(
            {
                "NEE": (
                    ["time", "lat", "lon"],
                    np.array(
                        [
                            [[1.0, 2.0], [3.0, 4.0]],
                            [[5.0, 6.0], [7.0, 8.0]],
                        ]
                    ),
                ),
            },
            coords={
                "time": np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]"),
                "lat": np.array([0.0, 2.0]),
                "lon": np.array([10.0, 40.0]),
            },
        )
        prior_flux.to_netcdf(run_dir / "prior_flux.nc")

        posterior_flux = xr.Dataset(
            {
                "NEE": (
                    ["time", "grid"],
                    np.array(
                        [
                            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                            [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                        ]
                    ),
                ),
            },
            coords={
                "time": np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]"),
                "grid": np.arange(7),
            },
        )
        posterior_flux.to_netcdf(run_dir / "post_flux_combined.nc")

        config = {
            "input_dir": str(input_dir) + os.sep,
            "output_dir": str(output_dir) + os.sep,
            "name": "test_run",
            "biosynthType": "None",
            "use_cycling": True,
            "use_regional_aggregation": True,
            "grid_file": "regional_grid.nc",
            "prior_flux_grid_file": "regional_grid.nc",
            "n_regions": 3,
        }

        post_process(2023, 8, config)

        prior_monthly_path = run_dir / "prior_flux_monthly_lat_lon.nc"
        post_monthly_path = run_dir / "post_flux_monthly_lat_lon.nc"
        assert prior_monthly_path.exists()
        assert post_monthly_path.exists()

        post_monthly = xr.open_dataset(post_monthly_path)
        expected_post = np.array(
            [
                [6.0, np.nan, 7.0, 8.0],
                [np.nan, 9.0, 10.0, np.nan],
                [11.0, 12.0, np.nan, np.nan],
            ]
        )
        np.testing.assert_allclose(post_monthly["NEE"].values, expected_post, equal_nan=True)
        post_monthly.close()

        output_plot = tmp_root / "analysis_increment_monthly.png"
        plot_analysis_increment_monthly(config, output_path=str(output_plot))

        assert output_plot.exists()
        assert output_plot.stat().st_size > 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_regional_cycling_post_process_derives_observation_outputs_when_inputs_exist():
    tmp_root = Path.cwd() / "_codex_regional_obs_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir, output_dir, run_dir, config, times = _make_regional_runtime(tmp_root, biosynth_type="TestBio")

        jacobian_dir = input_dir / "jacobian"
        jacobian_dir.mkdir(parents=True, exist_ok=True)
        jacobian = xr.Dataset(
            {
                "H": (
                    ["obs_time", "station", "time", "grid"],
                    np.array(
                        [
                            [[[1.0, 0.0]], [[0.0, 1.0]]],
                            [[[1.0, 0.0]], [[0.0, 1.0]]],
                        ]
                    ),
                )
            },
            coords={
                "obs_time": times,
                "station": ["YC", "HXW"],
                "time": [0],
                "grid": np.arange(2),
            },
        )
        jacobian.to_netcdf(jacobian_dir / "jacobian_test.nc")

        synth_dir = input_dir / "observations" / "synthetic"
        synth_dir.mkdir(parents=True, exist_ok=True)
        observations = xr.Dataset(
            {
                "dat_X": (["station", "obs_time"], np.array([[100.0, 101.0], [200.0, 201.0]])),
                "pressure": (["station", "obs_time"], np.ones((2, 2)) * 101325.0),
                "temperature": (["station", "obs_time"], np.ones((2, 2)) * 20.0),
            },
            coords={"station": ["YC", "HXW"], "obs_time": times},
        )
        observations.to_netcdf(synth_dir / "synth_TestBio.nc")

        post_process(2023, 8, config)

        with xr.open_dataset(run_dir / "prior_observations.nc") as prior_obs:
            np.testing.assert_allclose(
                prior_obs["dat_X"].values,
                np.array([[1.0, 2.0], [10.0, 20.0]]),
            )
            assert "dat_C" in prior_obs

        with xr.open_dataset(run_dir / "post_observations.nc") as post_obs:
            np.testing.assert_allclose(
                post_obs["dat_X"].values,
                np.array([[7.0, 8.0], [70.0, 80.0]]),
            )

        with xr.open_dataset(run_dir / "true_observations.nc") as true_obs:
            np.testing.assert_allclose(
                true_obs["dat_X"].values,
                np.array([[4.0, 5.0], [40.0, 50.0]]),
            )
    finally:
        shutil.rmtree(tmp_root)


def test_rawobs_late_temporal_post_process_prefers_cycle_diagnostics_for_observation_outputs():
    tmp_root = Path.cwd() / "_codex_rawobs_diag_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir, output_dir, run_dir, config, times = _make_regional_runtime(tmp_root, biosynth_type="TestBio")
        config.update(
            {
                "use_raw_observation_operator": True,
                "use_late_temporal_aggregation": True,
                "sub_daily_agg": "1h",
                "window_length": 2,
                "cycle_interval": 2,
                "stations": ["YC", "HXW"],
            }
        )

        synth_dir = input_dir / "observations" / "synthetic"
        synth_dir.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                "dat_X": (["station", "obs_time"], np.array([[100.0, 101.0], [200.0, 201.0]])),
                "pressure": (["station", "obs_time"], np.ones((2, 2)) * 101325.0),
                "temperature": (["station", "obs_time"], np.ones((2, 2)) * 20.0),
            },
            coords={"station": ["YC", "HXW"], "obs_time": times},
        ).to_netcdf(synth_dir / "synth_TestBio.nc")

        cycle_dir = run_dir / "cycle_001"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                "y_obs": (["observation"], np.array([100.0, 200.0, 101.0, 201.0])),
                "y_prior": (["observation"], np.array([1.0, 10.0, 2.0, 20.0])),
                "y_posterior": (["observation"], np.array([3.0, 30.0, 4.0, 40.0])),
            }
        ).to_netcdf(cycle_dir / "diagnostics.nc")

        post_process(2023, 8, config)

        with xr.open_dataset(run_dir / "prior_observations.nc") as prior_obs:
            np.testing.assert_allclose(
                prior_obs["dat_X"].values,
                np.array([[1.0, 2.0], [10.0, 20.0]]),
            )

        with xr.open_dataset(run_dir / "post_observations.nc") as post_obs:
            np.testing.assert_allclose(
                post_obs["dat_X"].values,
                np.array([[3.0, 4.0], [30.0, 40.0]]),
            )

        with xr.open_dataset(run_dir / "observations.nc") as observations:
            np.testing.assert_allclose(
                observations["dat_X"].values,
                np.array([[100.0, 101.0], [200.0, 201.0]]),
            )
    finally:
        shutil.rmtree(tmp_root)


def test_match_flux_to_jacobian_grid_preserves_sum_semantics_for_landcell_posteriors():
    target_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1, 1, 1]], dtype=float)),
            "grididx": (["lat", "lon"], np.array([[0, 1, 2, 3]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 0, 1, 1]], dtype=float)),
        },
        coords={
            "lat": np.array([0.0]),
            "lon": np.array([10.0, 20.0, 30.0, 40.0]),
        },
    )

    flux_dataset = xr.Dataset(
        {
            "NEE": (
                ["time", "grid"],
                np.array(
                    [
                        [1.0, 2.0, 10.0, 20.0],
                        [3.0, 4.0, 30.0, 40.0],
                    ]
                ),
            )
        },
        coords={
            "time": np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]"),
            "grid": np.arange(4),
        },
    )

    jacobian = xr.Dataset(coords={"grid": np.array([0, 1])})
    config = {
        "use_regional_aggregation": True,
        "flux_aggregation_method": "sum",
        "n_regions": 2,
    }

    projected = post_process_module._match_flux_to_jacobian_grid(
        flux_dataset,
        jacobian,
        config,
        target_grid,
    )

    np.testing.assert_allclose(
        projected["NEE"].values,
        np.array(
            [
                [3.0, 30.0],
                [7.0, 70.0],
            ]
        ),
    )


def test_compute_model_observations_aligns_flux_by_timestamp_not_row_index():
    jacobian = xr.Dataset(
        {
            "H": (
                ["obs_time", "station", "time", "grid"],
                np.array(
                    [
                        [[[1.0]]],
                        [[[1.0]]],
                    ]
                ),
            )
        },
        coords={
            "obs_time": np.array(
                [
                    "2023-08-01T00:00:00",
                    "2023-08-01T03:00:00",
                ],
                dtype="datetime64[ns]",
            ),
            "station": ["YC"],
            "time": [0],
            "grid": [0],
        },
    )

    flux_dataset = xr.Dataset(
        {
            "NEE": (
                ["time", "grid"],
                np.array([[5.0]]),
            )
        },
        coords={
            "time": np.array(["2023-08-01T03:00:00"], dtype="datetime64[ns]"),
            "grid": [0],
        },
    )

    simulated = post_process_module._compute_model_observations(jacobian, flux_dataset)

    np.testing.assert_allclose(simulated, np.array([[0.0, 5.0]]))


def test_regional_cycling_post_process_ignores_nan_jacobian_entries_in_observation_products():
    tmp_root = Path.cwd() / "_codex_regional_obs_nan_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir, _, run_dir, config, times = _make_regional_runtime(tmp_root, biosynth_type="TestBio")

        jacobian_dir = input_dir / "jacobian"
        jacobian_dir.mkdir(parents=True, exist_ok=True)
        jacobian = xr.Dataset(
            {
                "H": (
                    ["obs_time", "station", "time", "grid"],
                    np.array(
                        [
                            [[[1.0, np.nan]], [[np.nan, 1.0]]],
                            [[[1.0, np.nan]], [[np.nan, 1.0]]],
                        ]
                    ),
                )
            },
            coords={
                "obs_time": times,
                "station": ["YC", "HXW"],
                "time": [0],
                "grid": np.arange(2),
            },
        )
        jacobian.to_netcdf(jacobian_dir / "jacobian_test.nc")

        synth_dir = input_dir / "observations" / "synthetic"
        synth_dir.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                "dat_X": (["station", "obs_time"], np.array([[100.0, 101.0], [200.0, 201.0]])),
                "pressure": (["station", "obs_time"], np.ones((2, 2)) * 101325.0),
                "temperature": (["station", "obs_time"], np.ones((2, 2)) * 20.0),
            },
            coords={"station": ["YC", "HXW"], "obs_time": times},
        ).to_netcdf(synth_dir / "synth_TestBio.nc")

        post_process(2023, 8, config)

        with xr.open_dataset(run_dir / "prior_observations.nc") as prior_obs:
            np.testing.assert_allclose(
                prior_obs["dat_X"].values,
                np.array([[1.0, 2.0], [10.0, 20.0]]),
            )
    finally:
        shutil.rmtree(tmp_root)


def test_regional_cycling_post_process_derives_uncertainty_lat_lon_when_covariance_exists():
    tmp_root = Path.cwd() / "_codex_regional_unc_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        _, _, run_dir, config, times = _make_regional_runtime(tmp_root)

        prior_cov_daily = xr.Dataset(
            {"B": (["time", "grid_1", "grid_2"], np.array([[[4.0, 0.0], [0.0, 9.0]]]))},
            coords={"time": [times[0]], "grid_1": np.arange(2), "grid_2": np.arange(2)},
        )
        prior_cov_daily.to_netcdf(run_dir / "prior_error_cov_daily.nc")
        prior_cov_monthly = xr.Dataset(
            {"B": (["grid_1", "grid_2"], np.array([[4.0, 0.0], [0.0, 9.0]]))},
            coords={"grid_1": np.arange(2), "grid_2": np.arange(2)},
        )
        prior_cov_monthly.to_netcdf(run_dir / "prior_error_cov_monthly.nc")

        post_cov_daily = xr.Dataset(
            {"A": (["time", "grid_1", "grid_2"], np.array([[[1.0, 0.0], [0.0, 16.0]]]))},
            coords={"time": [times[0]], "grid_1": np.arange(2), "grid_2": np.arange(2)},
        )
        post_cov_daily.to_netcdf(run_dir / "post_error_cov_daily.nc")
        post_cov_monthly = xr.Dataset(
            {"A": (["grid_1", "grid_2"], np.array([[1.0, 0.0], [0.0, 16.0]]))},
            coords={"grid_1": np.arange(2), "grid_2": np.arange(2)},
        )
        post_cov_monthly.to_netcdf(run_dir / "post_error_cov_monthly.nc")

        post_process(2023, 8, config)

        with xr.open_dataset(run_dir / "prior_error_sd_monthly_lat_lon.nc") as prior_sd:
            np.testing.assert_allclose(prior_sd["NEE_unc"].values, np.array([[2.0, 3.0]]))

        with xr.open_dataset(run_dir / "post_error_sd_monthly_lat_lon.nc") as post_sd:
            np.testing.assert_allclose(post_sd["NEE_unc"].values, np.array([[1.0, 4.0]]))
    finally:
        shutil.rmtree(tmp_root)


def test_regional_cycling_post_process_skips_optional_outputs_when_inputs_missing():
    tmp_root = Path.cwd() / "_codex_regional_skip_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        _, _, run_dir, config, _ = _make_regional_runtime(tmp_root)

        post_process(2023, 8, config)

        assert not (run_dir / "prior_observations.nc").exists()
        assert not (run_dir / "post_observations.nc").exists()
        assert not (run_dir / "true_observations.nc").exists()
        assert not (run_dir / "prior_error_sd_monthly_lat_lon.nc").exists()
        assert not (run_dir / "post_error_sd_monthly_lat_lon.nc").exists()
    finally:
        shutil.rmtree(tmp_root)
