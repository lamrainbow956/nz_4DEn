import importlib
import json
import uuid
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from scripts.compare_dilution_compression import (
    apply_time_aggregation_blocks,
    build_hx_dataset,
    build_hx_payload,
    build_space_compressed_dilution,
    build_space_time_compressed_dilution,
    build_time_compressed_dilution,
    compare_hx_arrays,
    flatten_station_obs_axis,
    load_cycle_raw_dilution,
    load_config,
    prepare_config,
    resolve_cycle_hours,
    summarize_difference,
    write_hx_outputs,
)


def test_summarize_difference_reports_basic_statistics():
    left = np.array([1.0, 3.0, 5.0])
    right = np.array([1.0, 1.0, 1.0])

    summary = summarize_difference(left, right)

    assert summary["n_values"] == 3
    assert summary["max_abs_diff"] == 4.0
    assert np.isclose(summary["mean_abs_diff"], 2.0)
    assert np.isclose(summary["rmse"], np.sqrt((0.0**2 + 2.0**2 + 4.0**2) / 3.0))


def test_compare_hx_arrays_reports_bias_and_correlation():
    hx_raw = np.array([1.0, 2.0, 3.0, 4.0])
    hx_cmp = np.array([1.5, 1.5, 3.5, 3.5])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert "bias" in summary
    assert "correlation" in summary
    assert np.isclose(summary["bias"], np.mean(hx_raw - hx_cmp))


def test_summarize_difference_rejects_shape_mismatch():
    left = np.array([[1.0], [2.0]])
    right = np.array([1.0, 2.0])

    try:
        summarize_difference(left, right)
    except ValueError as exc:
        assert "matching shapes" in str(exc)
    else:
        raise AssertionError("Expected summarize_difference to reject shape mismatch")


def test_compare_hx_arrays_handles_constant_inputs_without_nan_correlation():
    hx_raw = np.array([1.0, 1.0, 1.0, 1.0])
    hx_cmp = np.array([1.0, 1.0, 1.0, 1.0])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert np.isfinite(summary["correlation"])
    assert summary["correlation"] == 1.0


def test_load_config_reads_yaml():
    path = Path(f"tests/test_scripts/_tmp_compare_dilution_config_{uuid.uuid4().hex}.yml")
    path.write_text(
        yaml.safe_dump({"name": "demo", "window_length": 8, "cycle_interval": 6}),
        encoding="utf-8",
    )
    try:
        config = load_config(path)
    finally:
        path.unlink(missing_ok=True)

    assert config["name"] == "demo"
    assert config["window_length"] == 8


def test_load_config_rejects_non_mapping_yaml():
    payload = yaml.safe_dump(["demo", "not-a-mapping"])

    with patch("builtins.open", mock_open(read_data=payload)):
        try:
            load_config("config.yml")
        except ValueError as exc:
            assert "mapping" in str(exc)
        else:
            raise AssertionError("Expected load_config to reject non-mapping YAML")


def test_resolve_cycle_hours_for_cycle_one():
    config = {"window_length": 8, "cycle_interval": 6}

    cycle_hours = resolve_cycle_hours(config, cycle_idx=1, n_time_steps=248)

    assert cycle_hours == [1, 2, 3, 4, 5, 6, 7, 8]


def test_prepare_config_adds_regional_fields_without_mutating_input(monkeypatch):
    source = {"use_regional_aggregation": True, "window_length": 8}
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
    regional_module = importlib.import_module("utils.regional_aggregation")

    def fake_sync(cfg):
        cfg["window_length"] = 9
        return cfg

    def fake_regions(cfg):
        return 2, {"0": [0], "1": [1]}, np.array([1.0, 2.0])

    monkeypatch.setattr(cycling_module, "sync_window_length_with_jacobian", fake_sync)
    monkeypatch.setattr(regional_module, "get_regional_aggregation_config", fake_regions)

    prepared = prepare_config(source)

    assert source == {"use_regional_aggregation": True, "window_length": 8}
    assert prepared["window_length"] == 9
    assert prepared["n_regions"] == 2
    assert prepared["region_map"] == {"0": [0], "1": [1]}


def test_flatten_station_obs_axis_keeps_station_obs_pairing():
    arr = np.arange(2 * 3 * 4).reshape(2, 3, 4)

    flat = flatten_station_obs_axis(arr)

    assert flat.shape == (2 * 4, 3)
    np.testing.assert_array_equal(flat[0], arr[0, :, 0])
    np.testing.assert_array_equal(flat[1], arr[0, :, 1])
    np.testing.assert_array_equal(flat[4], arr[1, :, 0])
    np.testing.assert_array_equal(flat[-1], arr[1, :, 3])


def test_apply_time_aggregation_blocks_averages_members():
    values = np.array([[1.0, 3.0, 5.0, 7.0]])
    groups = [[0, 1], [2, 3]]

    out = apply_time_aggregation_blocks(values, groups)

    np.testing.assert_allclose(out, np.array([[4.0, 12.0]]))


def test_load_cycle_raw_dilution_reads_cycle_member_files(monkeypatch):
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")

    dilution_dir = Path(f"tests/test_scripts/_tmp_dilution_{uuid.uuid4().hex}")
    dilution_dir.mkdir(parents=True, exist_ok=True)

    times0 = pd.date_range("2023-07-31T18:00:00", periods=6, freq="1h")
    times1 = pd.date_range("2023-07-31T21:00:00", periods=6, freq="1h")

    for filename, obs_time, times, value in [
        ("dilution_20230801T00.nc", pd.Timestamp("2023-08-01T00:00:00"), times0, 1.0),
        ("dilution_20230801T03.nc", pd.Timestamp("2023-08-01T03:00:00"), times1, 2.0),
    ]:
        ds = xr.Dataset(
            {
                "foot": (
                    ("lat", "lon", "time", "station", "obs_time"),
                    np.full((1, 1, 6, 2, 1), value, dtype=float),
                )
            },
            coords={
                "lat": [0.0],
                "lon": [0.0],
                "time": times,
                "station": ["HXW", "YC"],
                "obs_time": [obs_time.to_datetime64()],
            },
        )
        ds.to_netcdf(dilution_dir / filename)

    monkeypatch.setattr(
        cycling_module,
        "get_obs_time_for_cycle_hour",
        lambda cycle_hour, config: pd.Timestamp("2023-08-01T00:00:00")
        if cycle_hour == 1
        else pd.Timestamp("2023-08-01T03:00:00"),
    )

    raw = load_cycle_raw_dilution({"input_dir": "unused"}, [1, 2], dilution_dir)

    assert raw.sizes["obs_time"] == 2
    assert raw.sizes["station"] == 2
    assert raw.sizes["time"] == 6
    np.testing.assert_array_equal(raw.coords["obs_time"].values, [np.datetime64("2023-08-01T00:00:00"), np.datetime64("2023-08-01T03:00:00")])
    assert raw.coords["time_values"].shape == (2, 6)


def test_load_cycle_raw_dilution_uses_default_input_dir_footprints(monkeypatch):
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
    root_dir = Path(f"tests/test_scripts/_tmp_input_root_{uuid.uuid4().hex}")
    dilution_dir = root_dir / "name" / "footprints"
    dilution_dir.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2023-07-31T18:00:00", periods=6, freq="1h")
    ds = xr.Dataset(
        {
            "foot": (
                ("lat", "lon", "time", "station", "obs_time"),
                np.full((1, 1, 6, 2, 1), 1.0, dtype=float),
            )
        },
        coords={
            "lat": [0.0],
            "lon": [0.0],
            "time": times,
            "station": ["HXW", "YC"],
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
        },
    )
    ds.to_netcdf(dilution_dir / "dilution_20230801T00.nc")

    monkeypatch.setattr(
        cycling_module,
        "get_obs_time_for_cycle_hour",
        lambda cycle_hour, config: pd.Timestamp("2023-08-01T00:00:00"),
    )

    raw = load_cycle_raw_dilution({"input_dir": str(root_dir)}, [1], None)

    assert raw.sizes["obs_time"] == 1
    assert raw.sizes["station"] == 2
    assert raw.sizes["time"] == 6


def test_load_cycle_raw_dilution_generates_missing_default_file(monkeypatch):
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
    util_module = importlib.import_module("util_funcs")
    root_dir = Path(f"tests/test_scripts/_tmp_input_root_{uuid.uuid4().hex}")
    footprints_dir = root_dir / "name" / "footprints"
    stilt_dir = root_dir / "name" / "stilt_fp"
    grid_dir = root_dir / "grid"
    footprints_dir.mkdir(parents=True, exist_ok=True)
    stilt_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)

    xr.Dataset({"grididx": (("lat", "lon"), np.array([[0]]))}, coords={"lat": [0.0], "lon": [0.0]}).to_netcdf(
        grid_dir / "grid.nc"
    )

    monkeypatch.setattr(
        cycling_module,
        "get_obs_time_for_cycle_hour",
        lambda cycle_hour, config: pd.Timestamp("2023-08-01T00:00:00"),
    )
    monkeypatch.setattr(util_module, "get_nc_files", lambda path, timestamp: ["dummy.nc"])

    def fake_stilt2dilution(stilt_fp_files, obs_time, time_str, config, grid):
        ds = xr.Dataset(
            {
                "foot": (
                    ("lat", "lon", "time", "station", "obs_time"),
                    np.full((1, 1, 6, 2, 1), 3.0, dtype=float),
                )
            },
            coords={
                "lat": [0.0],
                "lon": [0.0],
                "time": pd.date_range("2023-07-31T18:00:00", periods=6, freq="1h"),
                "station": ["HXW", "YC"],
                "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            },
        )
        ds.to_netcdf(footprints_dir / f"dilution_{time_str}.nc")
        return ds

    monkeypatch.setattr(util_module, "stilt2dilution", fake_stilt2dilution)

    raw = load_cycle_raw_dilution({"input_dir": str(root_dir), "grid_file": "grid.nc"}, [1], None)

    assert raw.sizes["obs_time"] == 1
    assert raw.sizes["station"] == 2
    assert raw.sizes["time"] == 6


def test_load_cycle_raw_dilution_rejects_missing_explicit_directory(monkeypatch):
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
    missing_dir = Path(f"tests/test_scripts/_missing_dilution_{uuid.uuid4().hex}")

    monkeypatch.setattr(
        cycling_module,
        "get_obs_time_for_cycle_hour",
        lambda cycle_hour, config: pd.Timestamp("2023-08-01T00:00:00"),
    )

    try:
        load_cycle_raw_dilution({"input_dir": "unused"}, [1], missing_dir)
    except FileNotFoundError as exc:
        assert "explicit dilution_dir" in str(exc)
    else:
        raise AssertionError("Expected missing explicit dilution_dir to raise FileNotFoundError")


def test_build_space_compressed_dilution_aggregates_by_regidx_and_ignores_nan_grididx():
    raw = xr.DataArray(
        np.array([[[[[1.0, 2.0, 3.0]]]]]),
        dims=("obs_time", "station", "time", "lat", "lon"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": [0],
            "lat": [0.0],
            "lon": [0.0, 1.0, 2.0],
            "time_values": (
                ("obs_time", "time"),
                np.array([["2023-08-01T00:00:00"]], dtype="datetime64[ns]"),
            ),
        },
        name="dilution",
    )
    flux = xr.Dataset(
        {"NEE": (("time", "lat", "lon"), np.array([[[2.0, 4.0, 8.0]]]))},
        coords={
            "time": pd.to_datetime(["2023-08-01T00:00:00"]),
            "lat": [0.0],
            "lon": [0.0, 1.0, 2.0],
        },
    )
    grid = xr.Dataset(
        {
            "grididx": (("lat", "lon"), np.array([[0.0, 1.0, np.nan]])),
            "regidx": (("lat", "lon"), np.array([[0.0, 1.0, np.nan]])),
            "land": (("lat", "lon"), np.array([[1, 1, 0]])),
        },
        coords={"lat": [0.0], "lon": [0.0, 1.0, 2.0]},
    )

    out = build_space_compressed_dilution(raw, {}, grid, flux, n_regions=3)

    assert out.sizes["grid"] == 3
    np.testing.assert_allclose(out.values[0, :, 0, 0], np.array([1.0, 2.0, 0.0]))


def test_build_time_compressed_dilution_sums_3h_blocks():
    raw = xr.DataArray(
        np.arange(1.0, 7.0).reshape(1, 1, 6, 1, 1),
        dims=("obs_time", "station", "time", "lat", "lon"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": np.arange(6),
            "lat": [0.0],
            "lon": [0.0],
            "time_values": (("obs_time", "time"), np.array([pd.date_range("2023-08-01T00:00:00", periods=6, freq="1h").to_numpy(dtype="datetime64[ns]")])),
        },
        name="dilution",
    )

    out = build_time_compressed_dilution(raw, {"sub_daily_agg": "3h"})

    np.testing.assert_allclose(out.values[0, 0, :, 0, 0], np.array([6.0, 15.0]))


def test_build_time_compressed_dilution_accepts_uppercase_hour_suffix():
    raw = xr.DataArray(
        np.arange(1.0, 7.0).reshape(1, 1, 6, 1, 1),
        dims=("obs_time", "station", "time", "lat", "lon"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": np.arange(6),
            "lat": [0.0],
            "lon": [0.0],
            "time_values": (("obs_time", "time"), np.array([pd.date_range("2023-08-01T00:00:00", periods=6, freq="1h").to_numpy(dtype="datetime64[ns]")])),
        },
        name="dilution",
    )

    out = build_time_compressed_dilution(raw, {"sub_daily_agg": "3H"})

    np.testing.assert_allclose(out.values[0, 0, :, 0, 0], np.array([6.0, 15.0]))


def test_build_time_compressed_dilution_keeps_partial_edge_bin():
    raw = xr.DataArray(
        np.arange(1.0, 6.0).reshape(1, 1, 5, 1, 1),
        dims=("obs_time", "station", "time", "lat", "lon"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": np.arange(5),
            "lat": [0.0],
            "lon": [0.0],
            "time_values": (("obs_time", "time"), np.array([pd.date_range("2023-08-01T00:00:00", periods=5, freq="1h").to_numpy(dtype="datetime64[ns]")])),
        },
        name="dilution",
    )

    out = build_time_compressed_dilution(raw, {"sub_daily_agg": "3h"})

    np.testing.assert_allclose(out.values[0, 0, :, 0, 0], np.array([6.0, 9.0]))


def test_build_time_compressed_dilution_preserves_empty_middle_bucket():
    raw = xr.DataArray(
        np.array([1.0, 2.0, 3.0]).reshape(1, 1, 3, 1, 1),
        dims=("obs_time", "station", "time", "lat", "lon"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": np.arange(3),
            "lat": [0.0],
            "lon": [0.0],
            "time_values": (
                ("obs_time", "time"),
                np.array([np.array(["2023-08-01T00:00:00", "2023-08-01T01:00:00", "2023-08-01T06:00:00"], dtype="datetime64[ns]")]),
            ),
        },
        name="dilution",
    )

    out = build_time_compressed_dilution(raw, {"sub_daily_agg": "3h"})

    assert out.sizes["time"] == 3
    np.testing.assert_allclose(out.values[0, 0, 0, 0, 0], 3.0)
    assert np.isnan(out.values[0, 0, 1, 0, 0])
    np.testing.assert_allclose(out.values[0, 0, 2, 0, 0], 3.0)


def test_build_space_time_compressed_dilution_sums_3h_blocks():
    space = xr.DataArray(
        np.arange(1.0, 7.0).reshape(1, 1, 6, 1),
        dims=("obs_time", "grid", "time", "station"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "grid": [0],
            "time": np.arange(6),
            "station": ["HXW"],
            "time_values": (("obs_time", "time"), np.array([pd.date_range("2023-08-01T00:00:00", periods=6, freq="1h").to_numpy(dtype="datetime64[ns]")])),
        },
        name="dilution",
    )

    out = build_space_time_compressed_dilution(space, {"sub_daily_agg": "3h"})

    np.testing.assert_allclose(out.values[0, 0, :, 0], np.array([6.0, 15.0]))


def test_build_hx_payload_contains_all_required_paths():
    hx = {
        "raw": np.array([1.0, 2.0]),
        "space": np.array([0.5, 1.5]),
        "time": np.array([1.0, 1.0]),
        "space_time": np.array([0.4, 1.4]),
    }

    payload = build_hx_payload(hx)

    assert "hx" in payload
    assert "comparisons" in payload
    assert "raw_vs_space" in payload["comparisons"]
    assert "raw_vs_space_time" in payload["comparisons"]
    assert payload["hx"]["raw"] == [1.0, 2.0]


def test_build_hx_dataset_uses_obs_time_and_station_axes():
    hx = {
        "raw": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "space": np.array([[0.5, 1.5], [2.5, 3.5]]),
        "time": np.array([[0.8, 1.8], [2.8, 3.8]]),
        "space_time": np.array([[0.4, 1.4], [2.4, 3.4]]),
    }

    dataset = build_hx_dataset(
        hx,
        obs_times=np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]"),
        stations=np.array(["HXW", "YC"], dtype=object),
    )

    assert set(dataset.data_vars) >= {"hx_raw", "hx_space", "hx_time", "hx_space_time"}
    assert dataset["hx_raw"].dims == ("obs_time", "station")
    np.testing.assert_allclose(dataset["hx_space_time"].values, hx["space_time"])


def test_write_hx_outputs_serializes_json_and_netcdf():
    output_dir = Path(f"tests/test_scripts/_tmp_hx_outputs_{uuid.uuid4().hex}")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison.json"
    nc_path = output_dir / "comparison.nc"

    hx = {
        "raw": np.array([[1.0, 2.0]]),
        "space": np.array([[0.5, 1.5]]),
        "time": np.array([[0.8, 1.8]]),
        "space_time": np.array([[0.4, 1.4]]),
    }
    metadata = {"cycle": 1, "label": "demo"}
    obs_times = np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]")
    stations = np.array(["HXW", "YC"], dtype=object)

    try:
        write_hx_outputs(json_path, nc_path, metadata, hx, obs_times, stations)

        saved_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert saved_json["cycle"] == 1
        assert saved_json["hx"]["raw"] == [[1.0, 2.0]]

        saved_nc = xr.open_dataset(nc_path)
        try:
            np.testing.assert_allclose(saved_nc["hx_time"].values, hx["time"])
        finally:
            saved_nc.close()
    finally:
        for path in [json_path, nc_path]:
            path.unlink(missing_ok=True)
        output_dir.rmdir()
