import shutil
import uuid
import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

cycling = importlib.import_module("fourdenvar.cycling_fourdenvar")
from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix
from fourdenvar.cycling_fourdenvar import (
    adjust_obs_for_inactive_background,
    build_background_error_covariance,
    build_cycle_prior,
    build_cycle_prior_from_posterior,
    _stitch_cycle_posteriors_by_time,
    extract_jacobian_for_cycle,
    extract_obs_for_cycle,
    save_cycle_output,
    summarize_late_temporal_diagnostics,
    sync_window_length_with_jacobian,
)
from fourdenvar.core.state_vector import StateVector


def test_extract_jacobian_for_cycle_uses_selected_obs_times():
    h_full = np.arange(4 * 2 * 3 * 5, dtype=float).reshape(4, 2, 3, 5)

    h_cycle = extract_jacobian_for_cycle(
        h_full,
        cycle_hours=[2, 3],
        n_grid=5,
        config={
            "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
            "backward_periods": 9,
            "sub_daily_agg": "3h",
            "window_length": 3,
        },
    )

    expected = np.array(
        [
            np.concatenate([h_full[1, 0, 0], h_full[1, 0, 1], h_full[1, 0, 2], np.zeros(5)]),
            np.concatenate([h_full[1, 1, 0], h_full[1, 1, 1], h_full[1, 1, 2], np.zeros(5)]),
            np.concatenate([np.zeros(5), h_full[2, 0, 0], h_full[2, 0, 1], h_full[2, 0, 2]]),
            np.concatenate([np.zeros(5), h_full[2, 1, 0], h_full[2, 1, 1], h_full[2, 1, 2]]),
        ]
    )
    np.testing.assert_array_equal(h_cycle, expected)


def test_extract_jacobian_for_cycle_maps_obs_rows_to_absolute_state_window():
    h_full = np.array(
        [
            [[[10.0], [20.0]]],
            [[[30.0], [40.0]]],
        ]
    )

    h_cycle = extract_jacobian_for_cycle(
        h_full,
        cycle_hours=[1, 2],
        n_grid=1,
        config={
            "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
            "backward_periods": 6,
            "sub_daily_agg": "3h",
        },
    )

    expected = np.array(
        [
            [10.0, 20.0, 0.0],
            [0.0, 30.0, 40.0],
        ]
    )
    np.testing.assert_array_equal(h_cycle, expected)


def test_extract_jacobian_for_cycle_keeps_full_state_window_for_partial_cycle():
    h_full = np.arange(4 * 2 * 3 * 5, dtype=float).reshape(4, 2, 3, 5)

    h_cycle = extract_jacobian_for_cycle(
        h_full,
        cycle_hours=[4],
        n_grid=5,
        config={
            "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
            "backward_periods": 9,
            "sub_daily_agg": "3h",
            "window_length": 3,
        },
    )

    expected = h_full[[3], :, :3, :].reshape(2, 15)
    np.testing.assert_array_equal(h_cycle, expected)


def test_extract_obs_for_cycle_matches_time_major_flattening():
    y_full = np.array(
        [
            [10.0, 11.0],
            [20.0, 21.0],
            [30.0, 31.0],
            [40.0, 41.0],
        ]
    )

    y_cycle = extract_obs_for_cycle(y_full, cycle_hours=[2, 4], config={})

    np.testing.assert_array_equal(y_cycle, np.array([20.0, 21.0, 40.0, 41.0]))


def test_cycling_fourdenvar_late_temporal_aggregation_builds_aggregated_operator(monkeypatch):
    captured = {}
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-late-temporal-{uuid.uuid4().hex}"
    root.mkdir(parents=True)

    class FakeDataset:
        sizes = {"obs_time": 3, "station": 2, "time": 3, "grid": 2}

        def close(self):
            return None

    class FakeEngine:
        def __init__(self, config):
            captured["envar_config"] = dict(config)

        def run(self, x_prior, H, y, R, B_static, B_flow, bias_models=None):
            captured["H"] = np.array(H, copy=True)
            captured["y"] = np.array(y, copy=True)
            captured["R"] = np.array(R, copy=True)
            return SimpleNamespace(
                x_final=x_prior,
                n_iterations=0,
                J_history=np.array([0.0]),
                J_prior=0.0,
                J_posterior=0.0,
                y_obs=np.array(y, copy=True),
                y_prior=np.zeros_like(y, dtype=float),
                y_posterior=np.zeros_like(y, dtype=float),
            )

    monkeypatch.setattr(cycling, "generate_jacobian_if_needed", lambda config, year, month: None)
    monkeypatch.setattr(cycling, "get_n_grid_from_jacobian", lambda config: 1)
    monkeypatch.setattr(cycling, "get_native_jacobian_grid_count", lambda config: 2)
    monkeypatch.setattr(cycling, "get_jacobian_start_date", lambda config: np.datetime64("2023-08-01T00:00:00"))
    monkeypatch.setattr(cycling, "sync_window_length_with_jacobian", lambda config: config)
    monkeypatch.setattr(cycling, "get_n_time_steps", lambda config: 3)
    monkeypatch.setattr(cycling, "resolve_jacobian_path", lambda config: "fake_jacobian.nc")
    monkeypatch.setattr(cycling.xr, "open_dataset", lambda path: FakeDataset())
    monkeypatch.setattr(cycling, "validate_jacobian_semantics", lambda jac, config, expected_obs_steps: None)
    monkeypatch.setattr(
        cycling,
        "get_regional_aggregation_config",
        lambda config: (1, {0: np.array([0, 1], dtype=int)}, {0: 1.0}),
    )
    monkeypatch.setattr(cycling, "load_native_region_ids_from_region_map_file", lambda config: [0, 1])
    monkeypatch.setattr(
        cycling,
        "load_all_observations",
        lambda config: (
            np.zeros((3, 2, 1, 2), dtype=float),
            np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0], dtype=float),
            np.eye(6),
        ),
    )
    monkeypatch.setattr(
        cycling,
        "build_hourly_native_response_source_for_cycle",
        lambda config, cycle_hours, jacobian_start_date, native_state_flux, state_times, dilution_dir=None: np.array(
            [
                [
                    [[1.0, 2.0]],
                    [[10.0, 20.0]],
                ],
                [
                    [[3.0, 4.0]],
                    [[30.0, 40.0]],
                ],
                [
                    [[5.0, 6.0]],
                    [[50.0, 60.0]],
                ],
            ],
            dtype=float,
        ),
    )
    monkeypatch.setattr(
        cycling,
        "extract_native_jacobian_for_cycle",
        lambda H_full, cycle_hours, config: H_full[: len(cycle_hours), :, 0, :].reshape(len(cycle_hours) * H_full.shape[1], H_full.shape[3]),
    )
    monkeypatch.setattr(
        cycling,
        "build_cycle_prior",
        lambda cycle_hours, config: StateVector(
            flux=np.array([[0.0]], dtype=float),
            time_coords=np.array([np.datetime64("2023-08-01T00:00:00")]),
            grid_coords=np.array([(0.0, 0.0)], dtype=object),
        ),
    )
    monkeypatch.setattr(cycling, "build_observation_error_covariance", lambda n_obs, config: np.eye(n_obs))
    monkeypatch.setattr(
        cycling,
        "build_background_error_covariance",
        lambda x_prior, config: (np.eye(x_prior.flux.size), np.eye(x_prior.flux.size)),
    )
    monkeypatch.setattr(
        cycling,
        "build_region_shape_operator_for_cycle",
        lambda cycle_hours, config: np.array([[1.0], [2.0]], dtype=float),
    )
    monkeypatch.setattr(cycling, "save_cycle_output", lambda *args, **kwargs: None)
    monkeypatch.setattr(cycling, "save_prior_flux_for_post_process", lambda config, output_dir: None)
    monkeypatch.setattr(cycling, "FourDEnVarEngine", FakeEngine)

    config = {
        "name": "test_2023_08",
        "use_regional_aggregation": True,
        "use_late_temporal_aggregation": True,
        "sub_daily_agg": "3h",
        "window_length": 3,
        "cycle_interval": 3,
        "stations": ["A", "B"],
        "n_regions": 1,
        "localization_cutoff": 100.0,
        "temporal_corr_len": 6.0,
        "hybrid_alpha": 0.5,
        "max_iterations": 1,
        "optimization_tol": 1e-6,
        "optimizer_method": "trust-constr",
    }

    try:
        results = cycling.cycling_fourdenvar(config, str(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=2,
        reduction="sum",
    )
    expected_native = np.array(
        [
            [1.0, 2.0],
            [10.0, 20.0],
            [3.0, 4.0],
            [30.0, 40.0],
            [5.0, 6.0],
            [50.0, 60.0],
        ],
        dtype=float,
    )
    expected_shape = np.array([[1.0], [2.0]], dtype=float)

    np.testing.assert_allclose(captured["H"], aggregation @ expected_native @ expected_shape)
    np.testing.assert_allclose(captured["y"], np.array([6.0, 60.0]))
    np.testing.assert_allclose(captured["R"], np.eye(2) * 3.0)
    assert "use_raw_observation_operator" not in captured["envar_config"]
    assert (
        captured["envar_config"]["observation_operator_source_path"]
        == "hourly_native_response"
    )
    assert len(results) == 1


def test_cycling_fourdenvar_raw_observation_control_path_labels_compressed_source(monkeypatch):
    captured = {}
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-raw-control-{uuid.uuid4().hex}"
    root.mkdir(parents=True)

    class FakeDataset:
        sizes = {"obs_time": 3, "station": 2, "time": 3, "grid": 2}

        def close(self):
            return None

    class FakeEngine:
        def __init__(self, config):
            captured["envar_config"] = dict(config)

        def run(self, x_prior, H, y, R, B_static, B_flow, bias_models=None):
            return SimpleNamespace(
                x_final=x_prior,
                n_iterations=0,
                J_history=np.array([0.0]),
                J_prior=0.0,
                J_posterior=0.0,
                y_obs=np.array(y, copy=True),
                y_prior=np.zeros_like(y, dtype=float),
                y_posterior=np.zeros_like(y, dtype=float),
            )

    monkeypatch.setattr(cycling, "generate_jacobian_if_needed", lambda config, year, month: None)
    monkeypatch.setattr(cycling, "get_n_grid_from_jacobian", lambda config: 1)
    monkeypatch.setattr(cycling, "get_native_jacobian_grid_count", lambda config: 2)
    monkeypatch.setattr(cycling, "get_jacobian_start_date", lambda config: np.datetime64("2023-08-01T00:00:00"))
    monkeypatch.setattr(cycling, "sync_window_length_with_jacobian", lambda config: config)
    monkeypatch.setattr(cycling, "get_n_time_steps", lambda config: 3)
    monkeypatch.setattr(cycling, "resolve_jacobian_path", lambda config: "fake_jacobian.nc")
    monkeypatch.setattr(cycling.xr, "open_dataset", lambda path: FakeDataset())
    monkeypatch.setattr(cycling, "validate_jacobian_semantics", lambda jac, config, expected_obs_steps: None)
    monkeypatch.setattr(
        cycling,
        "get_regional_aggregation_config",
        lambda config: (1, {0: np.array([0, 1], dtype=int)}, {0: 1.0}),
    )
    monkeypatch.setattr(cycling, "load_native_region_ids_from_region_map_file", lambda config: [0, 1])
    monkeypatch.setattr(
        cycling,
        "load_all_observations",
        lambda config: (
            np.zeros((3, 2, 1, 2), dtype=float),
            np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0], dtype=float),
            np.eye(6),
        ),
    )
    monkeypatch.setattr(
        cycling,
        "build_cycle_prior",
        lambda cycle_hours, config: StateVector(
            flux=np.array([[0.0]], dtype=float),
            time_coords=np.array([np.datetime64("2023-08-01T00:00:00")]),
            grid_coords=np.array([(0.0, 0.0)], dtype=object),
        ),
    )
    monkeypatch.setattr(cycling, "build_observation_error_covariance", lambda n_obs, config: np.eye(n_obs))
    monkeypatch.setattr(
        cycling,
        "build_background_error_covariance",
        lambda x_prior, config: (np.eye(x_prior.flux.size), np.eye(x_prior.flux.size)),
    )
    monkeypatch.setattr(
        cycling,
        "build_region_shape_operator_for_cycle",
        lambda cycle_hours, config: np.array([[1.0], [2.0]], dtype=float),
    )
    monkeypatch.setattr(cycling, "save_cycle_output", lambda *args, **kwargs: None)
    monkeypatch.setattr(cycling, "save_prior_flux_for_post_process", lambda config, output_dir: None)
    monkeypatch.setattr(cycling, "FourDEnVarEngine", FakeEngine)

    config = {
        "name": "test_2023_08",
        "use_regional_aggregation": True,
        "use_raw_observation_operator": True,
        "use_late_temporal_aggregation": False,
        "sub_daily_agg": "3h",
        "window_length": 3,
        "cycle_interval": 3,
        "stations": ["A", "B"],
        "n_regions": 1,
        "localization_cutoff": 100.0,
        "temporal_corr_len": 6.0,
        "hybrid_alpha": 0.5,
        "max_iterations": 1,
        "optimization_tol": 1e-6,
        "optimizer_method": "trust-constr",
    }

    try:
        cycling.cycling_fourdenvar(config, str(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    assert captured["envar_config"]["use_raw_observation_operator"] is True
    assert (
        captured["envar_config"]["observation_operator_source_path"]
        == "compressed_jacobian_file"
    )


def test_summarize_late_temporal_diagnostics_reports_rmse():
    hourly = np.array([[1.0, 2.0], [3.0, 4.0]])
    aggregated = np.array([[1.0, 2.5]])

    summary = summarize_late_temporal_diagnostics(hourly_hx=hourly, aggregated_hx=aggregated)

    assert "rmse" in summary
    assert summary["n_hourly_values"] == 4


def test_save_cycle_output_persists_late_temporal_diagnostics():
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-diag-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    x_final = StateVector(
        flux=np.array([[1.0]], dtype=float),
        time_coords=np.array([np.datetime64("2023-08-01T00:00:00")]),
        grid_coords=np.array([(0.0, 0.0)], dtype=object),
    )
    result = SimpleNamespace(
        x_final=x_final,
        n_iterations=1,
        J_history=np.array([1.0, 0.5]),
        J_prior=1.0,
        J_posterior=0.5,
        y_obs=np.array([6.0, 60.0]),
        y_prior=np.array([4.0, 40.0]),
        y_posterior=np.array([5.0, 50.0]),
        late_temporal_diagnostics={
            "source_path": "hourly_native_response",
            "hourly_hx": np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0]),
            "aggregated_hx": np.array([6.0, 60.0]),
            "aggregated_y": np.array([6.5, 61.0]),
            "summary": {
                "n_hourly_values": 6,
                "n_aggregated_values": 2,
                "rmse": 42.0,
            },
        },
    )

    try:
        save_cycle_output(result, cycle_idx=1, output_dir=str(root), config={})

        diag_ds = xr.open_dataset(root / "cycle_001" / "diagnostics.nc")
        try:
            assert str(diag_ds["late_temporal_source_path"].values) == "hourly_native_response"
            np.testing.assert_allclose(diag_ds["late_temporal_hourly_hx"].values, np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0]))
            np.testing.assert_allclose(diag_ds["late_temporal_aggregated_hx"].values, np.array([6.0, 60.0]))
            np.testing.assert_allclose(diag_ds["late_temporal_aggregated_y"].values, np.array([6.5, 61.0]))
            assert float(diag_ds["late_temporal_rmse"].values) == 42.0
            assert int(diag_ds["late_temporal_n_hourly_values"].values) == 6
        finally:
            diag_ds.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_adjust_obs_for_inactive_background_subtracts_native_inactive_prior():
    y_cycle = np.array([10.0, 20.0])
    h_cycle_native = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 0.0, 2.0],
        ]
    )
    x_prior_native = np.array(
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ]
    )
    config = {
        "subtract_inactive_background": True,
        "native_region_ids": [0],
    }

    adjusted = adjust_obs_for_inactive_background(y_cycle, h_cycle_native, x_prior_native, config)

    # inactive region is native column 1 at each time bin:
    # row0 subtraction = 2*6 + 4*8 = 44
    # row1 subtraction = 1*6 + 2*8 = 22
    np.testing.assert_allclose(adjusted, np.array([-34.0, -2.0]))


def test_build_cycle_prior_from_posterior_keeps_3h_time_spacing():
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-overlap-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    prior_path = root / "prior.nc"
    times = np.array(
        [
            np.datetime64("2023-07-31T18:00:00"),
            np.datetime64("2023-07-31T19:00:00"),
            np.datetime64("2023-07-31T20:00:00"),
            np.datetime64("2023-07-31T21:00:00"),
            np.datetime64("2023-07-31T22:00:00"),
            np.datetime64("2023-07-31T23:00:00"),
            np.datetime64("2023-08-01T00:00:00"),
            np.datetime64("2023-08-01T01:00:00"),
            np.datetime64("2023-08-01T02:00:00"),
            np.datetime64("2023-08-01T03:00:00"),
            np.datetime64("2023-08-01T04:00:00"),
            np.datetime64("2023-08-01T05:00:00"),
            np.datetime64("2023-08-01T06:00:00"),
            np.datetime64("2023-08-01T07:00:00"),
            np.datetime64("2023-08-01T08:00:00"),
        ]
    )
    xr.Dataset(
        data_vars={"NEE": (("time", "grid"), np.arange(15, dtype=float).reshape(15, 1))},
        coords={"time": times, "grid": [0]},
    ).to_netcdf(prior_path)

    previous_posterior = {
        "flux": np.array([[10.0], [20.0], [30.0]]),
        "cycle_hours": [1, 2, 3],
        "time_coords": np.array(
            [
                np.datetime64("2023-07-31T15:00:00"),
                np.datetime64("2023-07-31T18:00:00"),
                np.datetime64("2023-07-31T21:00:00"),
            ]
        ),
    }
    config = {
        "prior_flux": str(prior_path),
        "grid_file": "missing.nc",
        "input_dir": str(root),
        "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
        "backward_periods": 9,
        "sub_daily_agg": "3h",
        "window_length": 3,
        "flux_scale": 1.0,
    }

    try:
        x_prior = build_cycle_prior_from_posterior(
            cycle_hours=[2, 3, 4],
            previous_posterior=previous_posterior,
            config=config,
        )

        np.testing.assert_array_equal(
            x_prior.time_coords,
            np.array(
                [
                    np.datetime64("2023-07-31T18:00:00"),
                    np.datetime64("2023-07-31T21:00:00"),
                    np.datetime64("2023-08-01T00:00:00"),
                    np.datetime64("2023-08-01T03:00:00"),
                    np.datetime64("2023-08-01T06:00:00"),
                ]
            ),
        )
        np.testing.assert_allclose(x_prior.flux[:, 0], np.array([20.0, 30.0, 7.0, 10.0, 13.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_build_cycle_prior_uses_backward_state_window_for_first_cycle():
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-prior-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    prior_path = root / "prior.nc"
    times = np.array(
        [
            np.datetime64("2023-07-31T18:00:00"),
            np.datetime64("2023-07-31T19:00:00"),
            np.datetime64("2023-07-31T20:00:00"),
            np.datetime64("2023-07-31T21:00:00"),
            np.datetime64("2023-07-31T22:00:00"),
            np.datetime64("2023-07-31T23:00:00"),
            np.datetime64("2023-08-01T00:00:00"),
            np.datetime64("2023-08-01T01:00:00"),
            np.datetime64("2023-08-01T02:00:00"),
        ]
    )
    ds = xr.Dataset(
        data_vars={"NEE": (("time", "grid"), np.arange(9, dtype=float).reshape(9, 1))},
        coords={"time": times, "grid": [0]},
    )
    ds.to_netcdf(prior_path)

    config = {
        "prior_flux": str(prior_path),
        "grid_file": "missing.nc",
        "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
        "backward_periods": 6,
        "sub_daily_agg": "3h",
        "flux_scale": 1.0,
        "input_dir": str(root),
    }

    try:
        x_prior = build_cycle_prior(cycle_hours=[1, 2], config=config)
        np.testing.assert_array_equal(
            x_prior.time_coords,
            np.array(
                [
                    np.datetime64("2023-07-31T18:00:00"),
                    np.datetime64("2023-07-31T21:00:00"),
                    np.datetime64("2023-08-01T00:00:00"),
                ]
            ),
        )
        np.testing.assert_allclose(x_prior.flux[:, 0], np.array([1.0, 4.0, 7.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_build_cycle_prior_regrids_to_native_jacobian_grid_before_region_merge(monkeypatch):
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-native-grid-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    prior_path = root / "prior_latlon.nc"

    times = np.array(
        [
            np.datetime64("2023-07-31T18:00:00"),
            np.datetime64("2023-07-31T19:00:00"),
            np.datetime64("2023-07-31T20:00:00"),
            np.datetime64("2023-07-31T21:00:00"),
            np.datetime64("2023-07-31T22:00:00"),
            np.datetime64("2023-07-31T23:00:00"),
            np.datetime64("2023-08-01T00:00:00"),
            np.datetime64("2023-08-01T01:00:00"),
            np.datetime64("2023-08-01T02:00:00"),
        ]
    )
    xr.Dataset(
        data_vars={"NEE": (("time", "lat", "lon"), np.ones((9, 2, 2), dtype=float))},
        coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    ).to_netcdf(prior_path)

    calls = []

    def fake_get_native_jacobian_grid_count(config):
        return 3

    def fake_regrid_flux_to_jacobian_grid(flux_full, n_source_grids, n_target_grids, config):
        calls.append(n_target_grids)
        return np.tile(np.array([[1.0, 2.0, 3.0]]), (flux_full.shape[0], 1))

    monkeypatch.setattr(cycling, "get_native_jacobian_grid_count", fake_get_native_jacobian_grid_count)
    monkeypatch.setattr(cycling, "regrid_flux_to_jacobian_grid", fake_regrid_flux_to_jacobian_grid)

    config = {
        "prior_flux": str(prior_path),
        "grid_file": "missing.nc",
        "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
        "jacobian_file": "jacobian_grid3_2023_08.nc",
        "input_dir": str(root),
        "jacobian_start_date": np.datetime64("2023-08-01T00:00:00"),
        "backward_periods": 6,
        "sub_daily_agg": "3h",
        "flux_scale": 1.0,
        "use_regional_aggregation": True,
        "n_regions": 2,
        "region_map": {0: np.array([0, 1]), 1: np.array([2])},
        "region_areas": {0: 1.0, 1: 1.0},
        "flux_aggregation_method": "mean",
    }

    try:
        x_prior = build_cycle_prior(cycle_hours=[1, 2], config=config)
        assert calls == [3]
        np.testing.assert_allclose(x_prior.flux[:, 0], np.array([1.5, 1.5, 1.5]))
        np.testing.assert_allclose(x_prior.flux[:, 1], np.array([3.0, 3.0, 3.0]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_stitch_cycle_posteriors_by_time_deduplicates_overlap_with_later_cycle_weight():
    ds1 = xr.Dataset(
        {"NEE": (("time", "grid"), np.array([[1.0], [3.0]]))},
        coords={
            "time": np.array(
                [
                    np.datetime64("2023-08-01T00:00:00"),
                    np.datetime64("2023-08-01T03:00:00"),
                ]
            ),
            "grid": [0],
        },
    )
    ds2 = xr.Dataset(
        {"NEE": (("time", "grid"), np.array([[9.0], [11.0]]))},
        coords={
            "time": np.array(
                [
                    np.datetime64("2023-08-01T03:00:00"),
                    np.datetime64("2023-08-01T06:00:00"),
                ]
            ),
            "grid": [0],
        },
    )

    stitched = _stitch_cycle_posteriors_by_time([ds1, ds2])

    np.testing.assert_array_equal(
        stitched["time"].values,
        np.array(
            [
                np.datetime64("2023-08-01T00:00:00"),
                np.datetime64("2023-08-01T03:00:00"),
                np.datetime64("2023-08-01T06:00:00"),
            ]
        ),
    )
    np.testing.assert_allclose(
        stitched["NEE"].values[:, 0],
        np.array([1.0, (1.0 * 3.0 + 2.0 * 9.0) / 3.0, 11.0]),
    )


def test_sync_window_length_with_jacobian_prefers_jacobian_time_dimension():
    root = Path("E:/CARBON-NZ/tests/.tmp") / f"cycling-jac-{uuid.uuid4().hex}"
    jac_dir = root / "jacobian"
    jac_dir.mkdir(parents=True)
    ds = xr.Dataset(
        data_vars={"H": (("obs_time", "station", "time", "grid"), np.zeros((2, 1, 8, 3)))},
        coords={
            "obs_time": [0, 1],
            "station": ["A"],
            "time": np.arange(8),
            "grid": np.arange(3),
        },
    )
    ds.to_netcdf(jac_dir / "jacobian_test.nc")

    config = {
        "input_dir": str(root),
        "jacobian_file": "jacobian_test.nc",
        "window_length": 6,
    }

    try:
        updated = sync_window_length_with_jacobian(config)
        assert updated["window_length"] == 8
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_build_background_error_covariance_defaults_to_diagonal_when_corr_disabled():
    x_prior = StateVector(
        flux=np.ones((2, 2), dtype=float),
        time_coords=np.array(
            [
                np.datetime64("2023-08-01T00:00:00"),
                np.datetime64("2023-08-01T03:00:00"),
            ]
        ),
        grid_coords=np.array([(30.0, 120.0), (31.0, 121.0)], dtype=object),
    )

    b_static, b_flow = build_background_error_covariance(
        x_prior,
        {
            "B_scale_static": 2.0,
            "B_scale_flow": 1.0,
        },
    )

    np.testing.assert_allclose(b_static, np.eye(4) * 2.0)
    np.testing.assert_allclose(b_flow, np.eye(4) * 1.0)


def test_build_background_error_covariance_adds_kronecker_time_space_correlations():
    x_prior = StateVector(
        flux=np.ones((2, 2), dtype=float),
        time_coords=np.array(
            [
                np.datetime64("2023-08-01T00:00:00"),
                np.datetime64("2023-08-01T03:00:00"),
            ]
        ),
        grid_coords=np.array([(30.0, 120.0), (30.0, 120.1)], dtype=object),
    )

    b_static, _ = build_background_error_covariance(
        x_prior,
        {
            "B_scale_static": 2.0,
            "B_scale_flow": 1.0,
            "B_spatial_corr": True,
            "B_spatial_corr_len": 200.0,
            "B_temporal_corr_len": 6.0,
        },
    )

    assert b_static.shape == (4, 4)
    np.testing.assert_allclose(np.diag(b_static), np.full(4, 2.0))
    assert b_static[0, 1] > 0.0
    assert b_static[0, 2] > 0.0
    assert b_static[0, 3] > 0.0


def test_build_background_error_covariance_respects_temporal_decay_between_aggregated_bins():
    x_prior = StateVector(
        flux=np.ones((3, 1), dtype=float),
        time_coords=np.array(
            [
                np.datetime64("2023-08-01T00:00:00"),
                np.datetime64("2023-08-01T03:00:00"),
                np.datetime64("2023-08-01T06:00:00"),
            ]
        ),
        grid_coords=np.array([(30.0, 120.0)], dtype=object),
    )

    b_static, _ = build_background_error_covariance(
        x_prior,
        {
            "B_scale_static": 1.0,
            "B_scale_flow": 1.0,
            "B_spatial_corr": True,
            "B_spatial_corr_len": 200.0,
            "B_temporal_corr_len": 3.0,
        },
    )

    assert b_static[0, 1] > b_static[0, 2]
