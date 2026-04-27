#!/usr/bin/env python

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def summarize_difference(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError(
            f"left and right must have matching shapes, got {left.shape} and {right.shape}"
        )
    diff = left - right
    abs_diff = np.abs(diff)
    return {
        "n_values": int(diff.size),
        "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "mean_abs_diff": float(np.mean(abs_diff)) if diff.size else 0.0,
        "max_abs_diff": float(np.max(abs_diff)) if diff.size else 0.0,
    }


def compare_hx_arrays(hx_raw, hx_cmp):
    hx_raw = np.asarray(hx_raw, dtype=float)
    hx_cmp = np.asarray(hx_cmp, dtype=float)
    summary = summarize_difference(hx_raw, hx_cmp)
    diff = hx_raw - hx_cmp
    summary["bias"] = float(np.mean(diff)) if diff.size else 0.0
    if diff.size >= 2:
        raw_std = float(np.std(hx_raw))
        cmp_std = float(np.std(hx_cmp))
        if raw_std == 0.0 or cmp_std == 0.0:
            summary["correlation"] = 1.0 if np.array_equal(hx_raw, hx_cmp) else 0.0
        else:
            summary["correlation"] = float(np.corrcoef(hx_raw, hx_cmp)[0, 1])
    else:
        summary["correlation"] = 1.0
    return summary


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping, got {type(config).__name__}")
    return config


def prepare_config(config):
    from fourdenvar.cycling_fourdenvar import sync_window_length_with_jacobian
    from utils.regional_aggregation import get_regional_aggregation_config

    config = copy.deepcopy(config)
    sync_window_length_with_jacobian(config)
    if config.get("use_regional_aggregation", False):
        n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        config["n_regions"] = n_regions
        config["region_map"] = region_map
        config["region_areas"] = region_areas
    return config


def resolve_cycle_hours(config, cycle_idx, n_time_steps):
    window_length = int(config.get("window_length", 6))
    cycle_interval = int(config.get("cycle_interval", 2))
    start_step = (cycle_idx - 1) * cycle_interval + 1
    end_step = min(start_step + window_length - 1, int(n_time_steps))
    return list(range(start_step, end_step + 1))


def flatten_station_obs_axis(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (obs_time, time, station), got shape {arr.shape}")
    return arr.transpose(0, 2, 1).reshape(arr.shape[0] * arr.shape[2], arr.shape[1])


def apply_time_aggregation_blocks(values, groups):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"Expected 2D array (n_series, n_time), got shape {values.shape}")

    reduced = np.zeros((values.shape[0], len(groups)), dtype=float)
    for idx, members in enumerate(groups):
        if len(members) == 0:
            raise ValueError("Time aggregation groups must not be empty")
        reduced[:, idx] = np.sum(values[:, members], axis=1)
    return reduced


def _as_data_array(dilution):
    if isinstance(dilution, xr.Dataset):
        if "dilution" in dilution.data_vars:
            return dilution["dilution"]
        if "foot" in dilution.data_vars:
            return dilution["foot"]
        raise ValueError("Dilution dataset must contain a 'dilution' or 'foot' variable")
    return dilution


def _as_flux_data_array(prior_flux_latlon):
    if isinstance(prior_flux_latlon, xr.Dataset):
        if "NEE" in prior_flux_latlon.data_vars:
            return prior_flux_latlon["NEE"]
        return list(prior_flux_latlon.data_vars.values())[0]
    return prior_flux_latlon


def _stack_time_coords(time_coords):
    lengths = {len(times) for times in time_coords}
    if len(lengths) != 1:
        raise ValueError("All dilution members must have the same time axis length")
    return np.stack([np.asarray(times, dtype="datetime64[ns]") for times in time_coords], axis=0)


def _resample_obs_member(block, time_values, freq):
    _validate_time_blocks(time_values, freq)
    return (
        block.assign_coords(time=pd.DatetimeIndex(time_values))
        .sortby("time")
        .resample(time=freq, origin=0)
        .sum(dim="time")
    )


def _concat_obs_blocks(blocks, time_coords):
    obs_coords = np.asarray([block.coords["obs_time"].values[0] for block in blocks], dtype="datetime64[ns]")
    stacked = xr.concat(blocks, dim="obs_time")
    return stacked.assign_coords(
        obs_time=obs_coords,
        time_values=(("obs_time", "time"), _stack_time_coords(time_coords)),
    )


def _parse_aggregation_hours(freq):
    freq_str = str(freq).strip().lower()
    if freq_str.endswith("h"):
        freq_str = freq_str[:-1]
    return int(float(freq_str))


def _validate_time_blocks(time_values, freq):
    time_values = np.asarray(time_values, dtype="datetime64[ns]")
    if time_values.size == 0:
        raise ValueError("Time aggregation requires at least one timestamp")


def load_cycle_raw_dilution(config, cycle_hours, dilution_dir):
    from fourdenvar.cycling_fourdenvar import get_obs_time_for_cycle_hour
    from util_funcs import get_nc_files, stilt2dilution

    default_dilution_dir = Path(config["input_dir"]) / "name" / "footprints"
    if dilution_dir is None:
        dilution_dir = default_dilution_dir
    else:
        dilution_dir = Path(dilution_dir)
    raw_members = []
    raw_time_coords = []

    for cycle_hour in cycle_hours:
        obs_time = pd.Timestamp(get_obs_time_for_cycle_hour(cycle_hour, config))
        time_str = obs_time.strftime("%Y%m%dT%H")
        dilution_path = dilution_dir / f"dilution_{time_str}.nc"
        if not dilution_path.exists():
            if dilution_dir != default_dilution_dir:
                raise FileNotFoundError(
                    f"Raw dilution file not found in explicit dilution_dir: {dilution_path}"
                )
            time_str_stilt = obs_time.strftime("%Y%m%d%H") + "00"
            stilt_dir = Path(config["input_dir"]) / "name" / "stilt_fp"
            stilt_fp_files = get_nc_files(str(stilt_dir), time_str_stilt)
            grid_file = config.get("prior_flux_grid_file", config.get("grid_file", "grid.nc"))
            grid_path = Path(config["input_dir"]) / "grid" / grid_file
            with xr.open_dataset(grid_path) as grid_ds:
                grid = grid_ds.load()
            stilt2dilution(stilt_fp_files, obs_time.to_pydatetime(), time_str, config, grid)
        if not dilution_path.exists():
            raise FileNotFoundError(f"Raw dilution file not found after generation attempt: {dilution_path}")

        ds = xr.open_dataset(dilution_path)
        try:
            dilution = ds["foot"].fillna(0).load().transpose("obs_time", "station", "time", "lat", "lon")
        finally:
            ds.close()

        if dilution.sizes.get("obs_time") != 1:
            raise ValueError(
                f"Expected one obs_time per raw dilution file, got {dilution.sizes.get('obs_time')}"
            )

        raw_time_coords.append(pd.to_datetime(dilution["time"].values).to_numpy(dtype="datetime64[ns]"))
        raw_members.append(
            dilution.isel(obs_time=0, drop=True)
            .expand_dims(obs_time=[obs_time.to_datetime64()])
            .assign_coords(time=np.arange(dilution.sizes["time"]))
        )

    return _concat_obs_blocks(raw_members, raw_time_coords)


def build_space_compressed_dilution(raw_dilution, config, grid, prior_flux_latlon):
    from util_funcs import get_valid_grid_indices, grid_weight_mean

    dilution = _as_data_array(raw_dilution).transpose("obs_time", "station", "time", "lat", "lon")
    flux = _as_flux_data_array(prior_flux_latlon)
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    unique_grid_indices = get_valid_grid_indices(grid)

    n_obs = dilution.sizes["obs_time"]
    n_station = dilution.sizes["station"]
    n_time = dilution.sizes["time"]
    n_grid = len(unique_grid_indices)
    weighted = np.zeros((n_obs, n_grid, n_time, n_station), dtype=float)

    for obs_idx in range(n_obs):
        for time_idx in range(n_time):
            flux_slice = flux.sel(time=pd.Timestamp(time_values[obs_idx, time_idx]))
            flat_flux = np.asarray(flux_slice.values, dtype=float).reshape(-1)
            for station_idx in range(n_station):
                dilution_flat = (
                    dilution.isel(obs_time=obs_idx, station=station_idx, time=time_idx).values.reshape(-1)
                )
                weighted[obs_idx, :, time_idx, station_idx] = grid_weight_mean(
                    np.asarray(dilution_flat, dtype=float),
                    flat_flux,
                    grid,
                )

    return xr.DataArray(
        weighted,
        dims=("obs_time", "grid", "time", "station"),
        coords={
            "obs_time": dilution.coords["obs_time"].values,
            "grid": np.arange(n_grid),
            "time": np.arange(n_time),
            "station": dilution.coords["station"].values,
            "time_values": (("obs_time", "time"), time_values),
        },
        name="dilution",
    )


def build_time_compressed_dilution(raw_dilution, config):
    dilution = _as_data_array(raw_dilution).transpose("obs_time", "station", "time", "lat", "lon")
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    blocks = []
    aggregated_time_coords = []

    for obs_idx in range(dilution.sizes["obs_time"]):
        block = _resample_obs_member(
            dilution.isel(obs_time=obs_idx, drop=True),
            time_values[obs_idx],
            config["sub_daily_agg"],
        )
        aggregated_time_coords.append(pd.to_datetime(block["time"].values).to_numpy(dtype="datetime64[ns]"))
        blocks.append(
            block.assign_coords(time=np.arange(block.sizes["time"])).expand_dims(
                obs_time=[dilution.coords["obs_time"].values[obs_idx]]
            )
        )

    return _concat_obs_blocks(blocks, aggregated_time_coords)


def build_space_time_compressed_dilution(space_dilution, config):
    dilution = _as_data_array(space_dilution).transpose("obs_time", "grid", "time", "station")
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    blocks = []
    aggregated_time_coords = []

    for obs_idx in range(dilution.sizes["obs_time"]):
        block = _resample_obs_member(
            dilution.isel(obs_time=obs_idx, drop=True),
            time_values[obs_idx],
            config["sub_daily_agg"],
        )
        aggregated_time_coords.append(pd.to_datetime(block["time"].values).to_numpy(dtype="datetime64[ns]"))
        blocks.append(
            block.assign_coords(time=np.arange(block.sizes["time"])).expand_dims(
                obs_time=[dilution.coords["obs_time"].values[obs_idx]]
            )
        )

    return _concat_obs_blocks(blocks, aggregated_time_coords)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    parser.parse_args()


if __name__ == "__main__":
    main()
