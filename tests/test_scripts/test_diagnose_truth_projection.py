import sys
import importlib
import shutil
import uuid
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_truth_projection import (
    _compute_projected_truth_by_cycle,
    _discover_flux_product,
    _flatten_observation_dataset,
    _load_projected_truth_observations,
    compute_projection_metrics,
    run_diagnostic,
    summarize_station_metrics,
)


def _local_tmp_path(name):
    path = Path(__file__).parent / f"_tmp_{name}_{uuid.uuid4().hex}"
    path.mkdir()
    return path


def test_compute_projection_metrics_reports_rmse_and_correlation():
    true = np.array([1.0, 2.0, 3.0])
    projected = np.array([1.0, 2.5, 2.5])

    metrics = compute_projection_metrics(true, projected)

    assert {"rmse", "mae", "bias", "correlation", "n_values"}.issubset(metrics)
    assert metrics["n_values"] == 3
    assert metrics["rmse"] > 0.0
    assert np.isclose(metrics["rmse"], np.sqrt(1.0 / 6.0))
    assert np.isclose(metrics["correlation"], np.sqrt(3.0) / 2.0)
    assert abs(metrics["bias"]) < 1e-12


def test_summarize_station_metrics_groups_by_station():
    stations = np.array(["HXW", "HXW", "YC", "YC"])
    true = np.array([1.0, 2.0, 10.0, 12.0])
    projected = np.array([1.0, 2.0, 9.0, 11.0])

    summary = summarize_station_metrics(stations, true, projected)

    assert "HXW" in summary["station_metrics"]
    assert "YC" in summary["station_metrics"]
    assert summary["station_metrics"]["HXW"]["rmse"] == 0.0
    assert summary["station_metrics"]["YC"]["rmse"] == 1.0


def test_flatten_observation_dataset_transposes_station_obs_time_to_projected_vector_order():
    tmp_path = _local_tmp_path("truth_projection")
    try:
        import xarray as xr

        path = tmp_path / "true_observations.nc"
        dataset = xr.Dataset(
            data_vars={
                "dat_X": (
                    ("station", "obs_time"),
                    np.array(
                        [
                            [10.0, 20.0],
                            [30.0, 40.0],
                        ]
                    ),
                )
            },
            coords={
                "station": np.array(["HXW", "YC"], dtype=object),
                "obs_time": np.array(["t0", "t1"], dtype=object),
            },
        )
        dataset.to_netcdf(path)

        values, stations, times = _flatten_observation_dataset(path)

        np.testing.assert_array_equal(values, np.array([10.0, 30.0, 20.0, 40.0]))
        np.testing.assert_array_equal(stations, np.array(["HXW", "YC", "HXW", "YC"], dtype=object))
        np.testing.assert_array_equal(times, np.array(["t0", "t0", "t1", "t1"], dtype=object))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_discover_flux_product_prefers_configured_true_flux_path_over_run_dir_fallback():
    tmp_path = _local_tmp_path("truth_projection")
    try:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        configured_truth = tmp_path / "configured_truth.nc"
        fallback_truth = run_dir / "true_flux.nc"
        configured_truth.write_text("configured", encoding="utf-8")
        fallback_truth.write_text("fallback", encoding="utf-8")

        discovered = _discover_flux_product({"true_flux_path": str(configured_truth)}, run_dir)

        assert discovered == configured_truth
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_compute_projected_truth_by_cycle_defaults_observation_aggregation_reduction_to_sum(monkeypatch):
    tmp_path = _local_tmp_path("truth_projection")
    try:
        cycling_fourdenvar = importlib.import_module("fourdenvar.cycling_fourdenvar")
        hourly_native_response = importlib.import_module("fourdenvar.hourly_native_response")
        late_temporal_aggregation = importlib.import_module("fourdenvar.late_temporal_aggregation")

        run_dir = tmp_path / "run"
        (run_dir / "cycle_001").mkdir(parents=True)
        truth_path = tmp_path / "truth.nc"
        truth_path.write_text("truth", encoding="utf-8")
        reductions = []

        monkeypatch.setattr(cycling_fourdenvar, "get_n_time_steps", lambda config: 2)
        monkeypatch.setattr(cycling_fourdenvar, "compute_cycle_hours", lambda cycle_idx, config, n_time_steps: np.array([0, 1]))
        monkeypatch.setattr(
            cycling_fourdenvar,
            "build_cycle_prior",
            lambda cycle_hours, config: SimpleNamespace(flux=np.array([[1.0]]), time_coords=np.arange(len(cycle_hours))),
        )
        monkeypatch.setattr(cycling_fourdenvar, "build_native_state_flux_for_cycle", lambda **kwargs: np.ones((1, 1)))
        monkeypatch.setattr(cycling_fourdenvar, "build_region_shape_operator_for_cycle", lambda cycle_hours, config: np.eye(1))
        monkeypatch.setattr(cycling_fourdenvar, "extract_native_jacobian_for_cycle", lambda h_full, cycle_hours, config: np.ones((2, 1)))
        monkeypatch.setattr(cycling_fourdenvar, "get_jacobian_start_date", lambda config: np.datetime64("2020-01-01"))
        monkeypatch.setattr(
            cycling_fourdenvar,
            "get_cycle_state_times",
            lambda cycle_hours, config: np.array(["2020-01-01", "2020-01-01T01"], dtype="datetime64[h]"),
        )
        monkeypatch.setattr(
            hourly_native_response,
            "build_hourly_native_response_source_for_cycle",
            lambda **kwargs: np.ones((2, 1, 1, 1)),
        )

        def fake_aggregation(obs_hours, sub_daily_agg, n_stations, reduction):
            reductions.append(reduction)
            return np.ones((1, len(obs_hours)))

        monkeypatch.setattr(late_temporal_aggregation, "build_cycle_observation_aggregation_matrix", fake_aggregation)
        monkeypatch.setattr(cycling_fourdenvar, "build_late_temporal_cycle_operator", lambda hourly, aggregation, shape: np.ones((1, 1)))
        monkeypatch.setattr("diagnose_truth_projection._regional_truth_state_for_cycle", lambda path, cycle_hours, config: np.array([[7.0]]))

        projected = _compute_projected_truth_by_cycle({"true_flux_path": str(truth_path), "region_map": {1: [0]}}, run_dir)

        assert reductions == ["sum"]
        np.testing.assert_array_equal(projected[0]["values"], np.array([7.0]))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_load_projected_truth_observations_recomputes_when_saved_product_exists(monkeypatch):
    tmp_path = _local_tmp_path("truth_projection")
    try:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "projected_truth_observations.nc").write_text("stale", encoding="utf-8")

        def fail_if_stale_product_is_read(path):
            raise AssertionError(f"stale projected truth product was read: {path}")

        def fake_compute(config, discovered_run_dir):
            assert discovered_run_dir == run_dir
            return (
                np.array([10.0, 20.0]),
                np.array(["STA", "STB"], dtype=object),
                np.array(["cycle_001", "cycle_001"], dtype=object),
            )

        monkeypatch.setattr("diagnose_truth_projection._flatten_observation_dataset", fail_if_stale_product_is_read)
        monkeypatch.setattr("diagnose_truth_projection._compute_projected_truth_observations", fake_compute)

        values, stations, cycles = _load_projected_truth_observations({}, run_dir)

        np.testing.assert_array_equal(values, np.array([10.0, 20.0]))
        np.testing.assert_array_equal(stations, np.array(["STA", "STB"], dtype=object))
        np.testing.assert_array_equal(cycles, np.array(["cycle_001", "cycle_001"], dtype=object))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_run_diagnostic_reports_station_and_cycle_metrics_for_true_and_observed_pairs(monkeypatch):
    tmp_path = _local_tmp_path("truth_projection")
    try:
        run_dir = tmp_path / "run"
        config_path = tmp_path / "config.yml"
        config_path.write_text("name: synthetic\n", encoding="utf-8")

        def fake_discover(run_dir_arg, names):
            assert run_dir_arg == run_dir
            return run_dir / names[0]

        def fake_flatten(path):
            if path.name == "true_observations.nc":
                return (
                    np.array([1.0, 2.0, 3.0, 4.0]),
                    np.array(["A", "A", "B", "B"], dtype=object),
                    np.arange(4).astype(str),
                )
            if path.name == "observations.nc":
                return (
                    np.array([1.0, 3.0, 2.0, 6.0]),
                    np.array(["A", "A", "B", "B"], dtype=object),
                    np.arange(4).astype(str),
                )
            raise AssertionError(f"unexpected observation path: {path}")

        def fake_projected(config, run_dir_arg):
            assert run_dir_arg == run_dir
            return (
                np.array([1.0, 2.5, 2.5, 5.0]),
                np.array(["A", "A", "B", "B"], dtype=object),
                np.arange(4).astype(str),
                np.array(["cycle_001", "cycle_001", "cycle_002", "cycle_002"], dtype=object),
            )

        monkeypatch.setattr("diagnose_truth_projection.load_config", lambda path: {"name": "synthetic"})
        monkeypatch.setattr("diagnose_truth_projection._discover_observation_product", fake_discover)
        monkeypatch.setattr("diagnose_truth_projection._flatten_observation_dataset", fake_flatten)
        monkeypatch.setattr("diagnose_truth_projection._load_projected_truth_observations", fake_projected)
        monkeypatch.setattr("diagnose_truth_projection._write_json", lambda payload, path: None)
        monkeypatch.setattr("diagnose_truth_projection._write_timeseries_png", lambda true, observed, projected, path: None)

        metrics = run_diagnostic(config_path, run_dir)

        assert "station_metrics" not in metrics
        assert "cycle_metrics" not in metrics
        assert set(metrics["station_summaries"]) == {"projected_vs_true", "projected_vs_observed"}
        assert set(metrics["cycle_summaries"]) == {"projected_vs_true", "projected_vs_observed"}
        assert np.isclose(metrics["station_summaries"]["projected_vs_true"]["station_metrics"]["A"]["rmse"], np.sqrt(0.125))
        assert np.isclose(metrics["station_summaries"]["projected_vs_observed"]["station_metrics"]["B"]["rmse"], np.sqrt(0.625))
        assert np.isclose(metrics["cycle_summaries"]["projected_vs_true"]["cycle_metrics"]["cycle_001"]["rmse"], np.sqrt(0.125))
        assert np.isclose(
            metrics["cycle_summaries"]["projected_vs_observed"]["cycle_metrics"]["cycle_002"]["rmse"],
            np.sqrt(0.625),
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_run_diagnostic_rejects_observation_length_mismatches(monkeypatch):
    tmp_path = _local_tmp_path("truth_projection")
    try:
        run_dir = tmp_path / "run"
        config_path = tmp_path / "config.yml"
        config_path.write_text("name: synthetic\n", encoding="utf-8")

        def fake_discover(run_dir_arg, names):
            return run_dir / names[0]

        def fake_flatten(path):
            if path.name == "true_observations.nc":
                return (np.array([1.0, 2.0, 3.0]), np.array(["A", "A", "B"], dtype=object), np.arange(3).astype(str))
            if path.name == "observations.nc":
                return (np.array([1.0, 2.0]), np.array(["A", "A"], dtype=object), np.arange(2).astype(str))
            raise AssertionError(f"unexpected observation path: {path}")

        monkeypatch.setattr("diagnose_truth_projection.load_config", lambda path: {"name": "synthetic"})
        monkeypatch.setattr("diagnose_truth_projection._discover_observation_product", fake_discover)
        monkeypatch.setattr("diagnose_truth_projection._flatten_observation_dataset", fake_flatten)
        monkeypatch.setattr(
            "diagnose_truth_projection._load_projected_truth_observations",
            lambda config, run_dir_arg: (
                np.array([1.0, 2.0, 3.0]),
                np.array(["A", "A", "B"], dtype=object),
                np.arange(3).astype(str),
                np.array(["cycle_001", "cycle_001", "cycle_001"], dtype=object),
            ),
        )

        with pytest.raises(ValueError, match="Observation length mismatch"):
            run_diagnostic(config_path, run_dir)
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
