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

from fourdenvar.late_temporal_aggregation import aggregate_hourly_obs_to_cycle_space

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

    if not groups:
        return np.zeros((values.shape[0], 0), dtype=float)

    group_sizes = {len(group) for group in groups}
    flattened_members = [member for group in groups for member in group]
    is_regular_partition = (
        len(group_sizes) == 1
        and group_sizes != {0}
        and flattened_members == list(range(values.shape[1]))
        and all(group == list(range(group[0], group[0] + len(group))) for group in groups)
    )
    if is_regular_partition:
        aggregated = aggregate_hourly_obs_to_cycle_space(
            hourly_obs=values.T,
            obs_hours=[member + 1 for member in flattened_members],
            sub_daily_agg=f"{next(iter(group_sizes))}h",
            reduction="sum",
        )
        return aggregated.T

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
    normalized_freq = str(freq).strip().lower()
    _validate_time_blocks(time_values, normalized_freq)
    datetime_index = pd.DatetimeIndex(time_values)
    order = np.argsort(datetime_index.view("int64"))
    datetime_index = datetime_index[order]
    block = block.isel(time=order)
    series_dims = [dim for dim in block.dims if dim != "time"]
    transposed = block.transpose("time", *series_dims)
    hourly_obs = transposed.values.reshape(transposed.sizes["time"], -1)
    obs_hours = datetime_index.to_numpy(dtype="datetime64[h]").astype(np.int64) + 1
    aggregated = aggregate_hourly_obs_to_cycle_space(
        hourly_obs=hourly_obs,
        obs_hours=obs_hours,
        sub_daily_agg=normalized_freq,
        reduction="sum",
    )
    bucket_times = pd.DatetimeIndex(datetime_index.floor(normalized_freq)).drop_duplicates()
    full_bucket_times = pd.date_range(
        start=bucket_times[0],
        end=bucket_times[-1],
        freq=normalized_freq,
    )
    reshaped = aggregated.reshape((aggregated.shape[0],) + tuple(transposed.sizes[dim] for dim in series_dims))
    reduced = xr.DataArray(
        reshaped,
        dims=("time", *series_dims),
        coords={"time": bucket_times.to_numpy(dtype="datetime64[ns]"), **{dim: transposed.coords[dim].values for dim in series_dims}},
        name=getattr(block, "name", None),
    )
    reduced = reduced.reindex(time=full_bucket_times.to_numpy(dtype="datetime64[ns]"))
    return reduced.transpose(*block.dims)


def _concat_obs_blocks(blocks, time_coords):
    obs_coords = np.asarray([block.coords["obs_time"].values[0] for block in blocks], dtype="datetime64[ns]")
    stacked = xr.concat(blocks, dim="obs_time")
    return stacked.assign_coords(
        obs_time=obs_coords,
        time_values=(("obs_time", "time"), _stack_time_coords(time_coords)),
    )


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


def _native_region_ids(grid, n_regions=None):
    regidx = np.asarray(grid["regidx"].values, dtype=float)
    land = np.asarray(grid["land"].values, dtype=float) if "land" in grid else np.ones_like(regidx)
    finite = np.isfinite(regidx) & (land == 1)

    if n_regions is not None:
        return np.arange(int(n_regions), dtype=int)

    if not np.any(finite):
        return np.array([], dtype=int)

    return np.arange(int(np.nanmax(regidx[finite])) + 1, dtype=int)


def _sum_weighted_cells_by_region(weighted_cells, grid, n_regions):
    regidx = np.asarray(grid["regidx"].values, dtype=float).reshape(-1)
    land = np.asarray(grid["land"].values, dtype=float).reshape(-1) if "land" in grid else np.ones_like(regidx)
    flat_values = np.asarray(weighted_cells, dtype=float).reshape(-1)
    numerators = np.zeros(int(n_regions), dtype=float)

    valid_region = np.isfinite(regidx) & (land == 1)
    valid_value = np.isfinite(flat_values)
    region_ids = regidx[valid_region].astype(int)
    weights = flat_values[valid_region & valid_value]
    region_ids = regidx[valid_region & valid_value].astype(int)
    if region_ids.size == 0:
        return numerators

    numerators += np.bincount(region_ids, weights=weights, minlength=int(n_regions))[: int(n_regions)]
    return numerators


def _mean_flux_by_region(flux_cells, grid, n_regions):
    regidx = np.asarray(grid["regidx"].values, dtype=float).reshape(-1)
    land = np.asarray(grid["land"].values, dtype=float).reshape(-1) if "land" in grid else np.ones_like(regidx)
    flat_flux = np.asarray(flux_cells, dtype=float).reshape(-1)
    means = np.zeros(int(n_regions), dtype=float)

    valid = np.isfinite(regidx) & (land == 1) & np.isfinite(flat_flux)
    if not np.any(valid):
        return means

    region_ids = regidx[valid].astype(int)
    sums = np.bincount(region_ids, weights=flat_flux[valid], minlength=int(n_regions))[: int(n_regions)]
    counts = np.bincount(region_ids, minlength=int(n_regions))[: int(n_regions)]
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def build_space_compressed_dilution(raw_dilution, config, grid, prior_flux_latlon, n_regions=None):
    
    dilution = _as_data_array(raw_dilution).transpose("obs_time", "station", "time", "lat", "lon")
    flux = _as_flux_data_array(prior_flux_latlon)
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    native_region_ids = _native_region_ids(grid, n_regions=n_regions)

    n_obs = dilution.sizes["obs_time"]
    n_station = dilution.sizes["station"]
    n_time = dilution.sizes["time"]
    n_region = len(native_region_ids)
    weighted = np.zeros((n_obs, n_region, n_time, n_station), dtype=float)

    for obs_idx in range(n_obs):
        for time_idx in range(n_time):
            flux_slice = flux.sel(time=pd.Timestamp(time_values[obs_idx, time_idx]))
            mean_flux = _mean_flux_by_region(flux_slice.values, grid, n_region)
            for station_idx in range(n_station):
                weighted_cells = (
                    dilution.isel(obs_time=obs_idx, station=station_idx, time=time_idx).values
                    * flux_slice.values
                )
                numerator = _sum_weighted_cells_by_region(weighted_cells, grid, n_region)
                weighted[obs_idx, :, time_idx, station_idx] = np.divide(
                    numerator,
                    mean_flux,
                    out=np.zeros_like(numerator),
                    where=mean_flux != 0.0,
                )

    return xr.DataArray(
        weighted,
        dims=("obs_time", "grid", "time", "station"),
        coords={
            "obs_time": dilution.coords["obs_time"].values,
            "grid": native_region_ids,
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


def _normalize_hx_inputs(hx):
    required_paths = ("raw", "space", "time", "space_time")
    missing = [name for name in required_paths if name not in hx]
    if missing:
        raise ValueError(f"Missing Hx paths: {missing}")

    normalized = {name: np.asarray(hx[name], dtype=float) for name in required_paths}
    reference_shape = normalized["raw"].shape
    for name, values in normalized.items():
        if values.shape != reference_shape:
            raise ValueError(
                f"All Hx arrays must have matching shapes, got raw={reference_shape} and "
                f"{name}={values.shape}"
            )
    return normalized


def build_hx_payload(hx):
    normalized = _normalize_hx_inputs(hx)
    return {
        "hx": {name: values.tolist() for name, values in normalized.items()},
        "comparisons": {
            "raw_vs_space": compare_hx_arrays(normalized["raw"], normalized["space"]),
            "raw_vs_time": compare_hx_arrays(normalized["raw"], normalized["time"]),
            "raw_vs_space_time": compare_hx_arrays(normalized["raw"], normalized["space_time"]),
            "space_vs_space_time": compare_hx_arrays(
                normalized["space"], normalized["space_time"]
            ),
        },
    }


def build_hx_dataset(hx, obs_times, stations):
    normalized = _normalize_hx_inputs(hx)
    obs_times = np.asarray(obs_times, dtype="datetime64[ns]")
    stations = np.asarray(stations)
    expected_shape = (obs_times.size, stations.size)

    dataset = xr.Dataset(
        coords={
            "obs_time": obs_times,
            "station": stations,
        }
    )
    for name, values in normalized.items():
        values_2d = np.asarray(values, dtype=float)
        if values_2d.shape != expected_shape:
            raise ValueError(
                f"Hx path '{name}' must have shape {expected_shape}, got {values_2d.shape}"
            )
        dataset[f"hx_{name}"] = xr.DataArray(
            values_2d,
            dims=("obs_time", "station"),
            coords={"obs_time": obs_times, "station": stations},
        )

    dataset["hx_diff_raw_space"] = dataset["hx_raw"] - dataset["hx_space"]
    dataset["hx_diff_raw_time"] = dataset["hx_raw"] - dataset["hx_time"]
    dataset["hx_diff_raw_space_time"] = dataset["hx_raw"] - dataset["hx_space_time"]
    dataset["hx_diff_space_space_time"] = dataset["hx_space"] - dataset["hx_space_time"]
    return dataset


def write_hx_outputs(json_path, nc_path, metadata, hx, obs_times, stations):
    json_path = Path(json_path)
    nc_path = Path(nc_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    nc_path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(metadata)
    payload.update(build_hx_payload(hx))
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    dataset = build_hx_dataset(hx, obs_times=obs_times, stations=stations)
    dataset.to_netcdf(nc_path)


def write_hx_plot(png_path, hx, cycle_hours, stations):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    normalized = _normalize_hx_inputs(hx)
    cycle_hours = np.asarray(cycle_hours, dtype=int)
    stations = np.asarray(stations, dtype=object)
    expected_shape = (cycle_hours.size, stations.size)

    for name, values in normalized.items():
        if values.shape != expected_shape:
            raise ValueError(
                f"Hx path '{name}' must have shape {expected_shape}, got {values.shape}"
            )

    required_stations = ["HXW", "YC"]
    selected_indices = []
    for station_name in required_stations:
        matches = np.where(stations == station_name)[0]
        if matches.size == 0:
            raise ValueError(
                f"write_hx_plot requires stations {required_stations}, got {stations.tolist()}"
            )
        selected_indices.append(int(matches[0]))

    labels = {
        "raw": "Hx_raw",
        "space": "Hx_space",
        "time": "Hx_time",
        "space_time": "Hx_space_time",
    }
    styles = {
        "raw": {"color": "black", "marker": "o"},
        "space": {"color": "tab:blue", "marker": "s"},
        "time": {"color": "tab:orange", "marker": "^"},
        "space_time": {"color": "tab:red", "marker": "D"},
    }

    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(selected_indices),
        1,
        figsize=(10, 3.8 * len(selected_indices)),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    for ax, station_idx in zip(axes, selected_indices):
        for name in ("raw", "space", "time", "space_time"):
            ax.plot(
                cycle_hours,
                normalized[name][:, station_idx],
                linewidth=1.8,
                markersize=5,
                label=labels[name],
                **styles[name],
            )
        ax.set_title(str(stations[station_idx]))
        ax.set_ylabel("Hx")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Cycle hour")
    axes[-1].set_xticks(cycle_hours)
    axes[0].legend(loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _grid_path_from_config(config):
    grid_file = config.get("prior_flux_grid_file", config.get("grid_file", "grid.nc"))
    return Path(config["input_dir"]) / "grid" / grid_file


def load_grid(config):
    grid_path = _grid_path_from_config(config)
    with xr.open_dataset(grid_path) as grid_ds:
        return grid_ds.load()


def load_prior_flux_grid(config, grid):
    prior_flux_path = Path(config["prior_flux"])
    with xr.open_dataset(prior_flux_path) as prior_ds:
        prior_flux = _as_flux_data_array(prior_ds).load()

    if "time" not in prior_flux.dims:
        raise ValueError("Prior flux must contain a time dimension")

    if {"lat", "lon"}.issubset(prior_flux.dims):
        flux = prior_flux.transpose("time", "lat", "lon")
        if (
            flux.sizes.get("lat") != grid.sizes.get("lat")
            or flux.sizes.get("lon") != grid.sizes.get("lon")
            or not np.array_equal(flux["lat"].values, grid["lat"].values)
            or not np.array_equal(flux["lon"].values, grid["lon"].values)
        ):
            flux = flux.interp(lat=grid["lat"], lon=grid["lon"], method="nearest")
    elif "grid" in prior_flux.dims:
        from util_funcs import get_valid_grid_indices

        grid_indices = np.asarray(grid["grididx"].values, dtype=float)
        unique_grid = np.asarray(get_valid_grid_indices(grid), dtype=int)
        flux_grid = prior_flux.transpose("time", "grid")
        if flux_grid.sizes["grid"] != unique_grid.size:
            raise ValueError(
                "Prior flux grid dimension does not match the native Jacobian grid size"
            )
        expanded = np.zeros((flux_grid.sizes["time"],) + grid_indices.shape, dtype=float)
        for col, grid_idx in enumerate(unique_grid):
            expanded[:, grid_indices == grid_idx] = flux_grid.isel(grid=col).values[:, None]
        flux = xr.DataArray(
            expanded,
            dims=("time", "lat", "lon"),
            coords={
                "time": flux_grid["time"].values,
                "lat": grid["lat"].values,
                "lon": grid["lon"].values,
            },
            name="NEE",
        )
    else:
        raise ValueError("Prior flux must be indexed either by (time, lat, lon) or (time, grid)")

    return flux * float(config.get("flux_scale", 0.5))


def _build_prior_time_lookup(prior_flux):
    times = np.asarray(prior_flux["time"].values, dtype="datetime64[ns]")
    return {time_value: idx for idx, time_value in enumerate(times)}


def _build_native_flux_lookup(prior_flux_grid, grid, n_regions):
    native_flux = np.zeros((prior_flux_grid.sizes["time"], int(n_regions)), dtype=float)
    for time_idx in range(prior_flux_grid.sizes["time"]):
        native_flux[time_idx, :] = _mean_flux_by_region(
            prior_flux_grid.isel(time=time_idx).values,
            grid,
            int(n_regions),
        )
    return xr.DataArray(
        native_flux,
        dims=("time", "grid"),
        coords={
            "time": prior_flux_grid["time"].values,
            "grid": np.arange(int(n_regions)),
        },
        name="prior_native",
    )


def _get_state_start_times_for_obs(obs_time, config):
    from fourdenvar.cycling_fourdenvar import get_cycle_timestep_hours, get_cycle_window_length

    timestep_hours = get_cycle_timestep_hours(config)
    lag_bins = get_cycle_window_length(config)
    backward_periods = int(config.get("backward_periods", lag_bins * timestep_hours))
    start_time = np.datetime64(obs_time, "ns") - np.timedelta64(backward_periods, "h")
    return np.array(
        [start_time + np.timedelta64(idx * timestep_hours, "h") for idx in range(lag_bins)],
        dtype="datetime64[ns]",
    )


def _state_time_lookup(x_prior_native):
    return {
        np.datetime64(state_time, "ns"): idx
        for idx, state_time in enumerate(np.asarray(x_prior_native.time_coords, dtype="datetime64[ns]"))
    }


def _interval_mean_prior_flux(prior_flux_grid, prior_time_lookup, start_time, stop_time):
    prior_times = np.array(list(prior_time_lookup.keys()), dtype="datetime64[ns]")
    members = prior_times[(prior_times >= start_time) & (prior_times < stop_time)]
    if members.size == 0:
        raise ValueError(f"No prior flux data found for interval [{start_time}, {stop_time})")
    member_indices = [prior_time_lookup[np.datetime64(member, "ns")] for member in members]
    return np.nanmean(prior_flux_grid.isel(time=member_indices).values, axis=0)


def build_raw_native_h_full(raw_dilution, prior_flux_grid, x_prior_native, config, grid):
    dilution = _as_data_array(raw_dilution).transpose("obs_time", "station", "time", "lat", "lon")
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    obs_times = np.asarray(dilution.coords["obs_time"].values, dtype="datetime64[ns]")
    prior_lookup = _build_prior_time_lookup(prior_flux_grid)
    state_lookup = _state_time_lookup(x_prior_native)
    lag_bins = len(_get_state_start_times_for_obs(obs_times[0], config))
    n_grid = x_prior_native.flux.shape[1]
    h_full = np.zeros((dilution.sizes["obs_time"], dilution.sizes["station"], lag_bins, n_grid), dtype=float)
    from fourdenvar.cycling_fourdenvar import get_cycle_timestep_hours

    timestep_hours = get_cycle_timestep_hours(config)

    for obs_idx, obs_time in enumerate(obs_times):
        state_starts = _get_state_start_times_for_obs(obs_time, config)
        hourly_times = time_values[obs_idx]
        for lag_idx, state_time in enumerate(state_starts):
            state_col = state_lookup.get(np.datetime64(state_time, "ns"))
            if state_col is None:
                continue
            state_flux = np.asarray(x_prior_native.flux[state_col], dtype=float)
            state_end = state_time + np.timedelta64(timestep_hours, "h")
            members = np.where((hourly_times >= state_time) & (hourly_times < state_end))[0]
            if members.size == 0:
                continue
            for station_idx in range(dilution.sizes["station"]):
                numerator = np.zeros(n_grid, dtype=float)
                for member_idx in members:
                    prior_idx = prior_lookup.get(np.datetime64(hourly_times[member_idx], "ns"))
                    if prior_idx is None:
                        raise ValueError(f"Missing prior flux timestamp {hourly_times[member_idx]}")
                    weighted = (
                        dilution.isel(obs_time=obs_idx, station=station_idx, time=member_idx).values
                        * prior_flux_grid.isel(time=prior_idx).values
                    )
                    numerator += _sum_weighted_cells_by_region(weighted, grid, n_grid)
                h_full[obs_idx, station_idx, lag_idx, :] = np.divide(
                    numerator,
                    state_flux,
                    out=np.zeros_like(numerator),
                    where=state_flux != 0.0,
                )
    return h_full


def build_time_native_h_full(time_dilution, prior_flux_grid, x_prior_native, config, grid):
    dilution = _as_data_array(time_dilution).transpose("obs_time", "station", "time", "lat", "lon")
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    state_lookup = _state_time_lookup(x_prior_native)
    prior_lookup = _build_prior_time_lookup(prior_flux_grid)
    n_grid = x_prior_native.flux.shape[1]
    h_full = np.zeros(
        (dilution.sizes["obs_time"], dilution.sizes["station"], dilution.sizes["time"], n_grid),
        dtype=float,
    )
    from fourdenvar.cycling_fourdenvar import get_cycle_timestep_hours

    timestep_hours = get_cycle_timestep_hours(config)

    for obs_idx in range(dilution.sizes["obs_time"]):
        for time_idx, state_time in enumerate(time_values[obs_idx]):
            state_col = state_lookup.get(np.datetime64(state_time, "ns"))
            if state_col is None:
                continue
            state_flux = np.asarray(x_prior_native.flux[state_col], dtype=float)
            state_end = np.datetime64(state_time, "ns") + np.timedelta64(timestep_hours, "h")
            interval_flux = _interval_mean_prior_flux(
                prior_flux_grid,
                prior_lookup,
                np.datetime64(state_time, "ns"),
                state_end,
            )
            for station_idx in range(dilution.sizes["station"]):
                weighted = dilution.isel(obs_time=obs_idx, station=station_idx, time=time_idx).values * interval_flux
                numerator = _sum_weighted_cells_by_region(weighted, grid, n_grid)
                h_full[obs_idx, station_idx, time_idx, :] = np.divide(
                    numerator,
                    state_flux,
                    out=np.zeros_like(numerator),
                    where=state_flux != 0.0,
                )
    return h_full


def build_space_native_h_full(space_dilution, prior_native_hourly, x_prior_native, config):
    dilution = _as_data_array(space_dilution).transpose("obs_time", "grid", "time", "station")
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    obs_times = np.asarray(dilution.coords["obs_time"].values, dtype="datetime64[ns]")
    state_lookup = _state_time_lookup(x_prior_native)
    prior_lookup = _build_prior_time_lookup(prior_native_hourly)
    lag_bins = len(_get_state_start_times_for_obs(obs_times[0], config))
    n_grid = x_prior_native.flux.shape[1]
    h_full = np.zeros((dilution.sizes["obs_time"], dilution.sizes["station"], lag_bins, n_grid), dtype=float)
    from fourdenvar.cycling_fourdenvar import get_cycle_timestep_hours

    timestep_hours = get_cycle_timestep_hours(config)

    for obs_idx, obs_time in enumerate(obs_times):
        state_starts = _get_state_start_times_for_obs(obs_time, config)
        hourly_times = time_values[obs_idx]
        for lag_idx, state_time in enumerate(state_starts):
            state_col = state_lookup.get(np.datetime64(state_time, "ns"))
            if state_col is None:
                continue
            state_flux = np.asarray(x_prior_native.flux[state_col], dtype=float)
            state_end = state_time + np.timedelta64(timestep_hours, "h")
            members = np.where((hourly_times >= state_time) & (hourly_times < state_end))[0]
            if members.size == 0:
                continue
            for station_idx in range(dilution.sizes["station"]):
                numerator = np.zeros(n_grid, dtype=float)
                for member_idx in members:
                    prior_idx = prior_lookup.get(np.datetime64(hourly_times[member_idx], "ns"))
                    if prior_idx is None:
                        raise ValueError(f"Missing native prior flux timestamp {hourly_times[member_idx]}")
                    numerator += (
                        dilution.isel(obs_time=obs_idx, grid=slice(None), time=member_idx, station=station_idx).values
                        * prior_native_hourly.isel(time=prior_idx).values
                    )
                h_full[obs_idx, station_idx, lag_idx, :] = np.divide(
                    numerator,
                    state_flux,
                    out=np.zeros_like(numerator),
                    where=state_flux != 0.0,
                )
    return h_full


def build_space_time_native_h_full(space_time_dilution):
    dilution = _as_data_array(space_time_dilution).transpose("obs_time", "grid", "time", "station")
    return dilution.transpose("obs_time", "station", "time", "grid").values


def _embed_local_h_full(local_h_full, cycle_hours):
    full_h = np.zeros(
        (max(cycle_hours), local_h_full.shape[1], local_h_full.shape[2], local_h_full.shape[3]),
        dtype=float,
    )
    for obs_idx, cycle_hour in enumerate(cycle_hours):
        full_h[cycle_hour - 1, :, :, :] = local_h_full[obs_idx]
    return full_h


def _project_cycle_operator_to_state(H_cycle_native, cycle_hours, config, x_prior, x_prior_native):
    from fourdenvar.cycling_fourdenvar import (
        aggregate_jacobian_for_cycle,
        build_region_shape_operator_for_cycle,
    )

    native_size = x_prior_native.to_flat().size
    state_size = x_prior.to_flat().size
    if native_size == state_size:
        return H_cycle_native

    if config.get("use_raw_observation_operator", False):
        shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
        return H_cycle_native @ shape_operator

    return aggregate_jacobian_for_cycle(H_cycle_native, config)


def compute_hx_paths(
    raw_dilution,
    space_dilution,
    time_dilution,
    space_time_dilution,
    prior_flux_grid,
    grid,
    cycle_hours,
    x_prior,
    x_prior_native,
    config,
):
    from fourdenvar.cycling_fourdenvar import extract_native_jacobian_for_cycle

    n_regions = x_prior_native.flux.shape[1]
    prior_native_hourly = _build_native_flux_lookup(prior_flux_grid, grid, n_regions)
    local_h_full = {
        "raw": build_raw_native_h_full(raw_dilution, prior_flux_grid, x_prior_native, config, grid),
        "space": build_space_native_h_full(space_dilution, prior_native_hourly, x_prior_native, config),
        "time": build_time_native_h_full(time_dilution, prior_flux_grid, x_prior_native, config, grid),
        "space_time": build_space_time_native_h_full(space_time_dilution),
    }

    hx = {}
    obs_shape = (
        len(cycle_hours),
        _as_data_array(raw_dilution).sizes["station"],
    )
    for name, local_values in local_h_full.items():
        h_full = _embed_local_h_full(local_values, cycle_hours)
        h_cycle_native = extract_native_jacobian_for_cycle(h_full, cycle_hours, config)
        h_cycle = _project_cycle_operator_to_state(
            h_cycle_native,
            cycle_hours,
            config,
            x_prior=x_prior,
            x_prior_native=x_prior_native,
        )
        hx[name] = (h_cycle @ x_prior.to_flat()).reshape(obs_shape)
    return hx


def _comparison_label(config):
    name = str(config.get("name", "comparison")).lower()
    tokens = [token for token in name.split("_") if token]
    label_tokens = []
    if "s500" in tokens:
        label_tokens.append("s500")
    if "b4" in tokens:
        label_tokens.append("b4")
    if "priorcov" in tokens:
        label_tokens.append("priorcov")
    if not label_tokens:
        label_tokens = [tokens[-1]] if tokens else ["comparison"]
    return "_".join(label_tokens)


def _default_output_paths(config, cycle_idx):
    output_root = Path(config.get("output_dir", REPO_ROOT / "results"))
    stem = f"dilution_comparison_cycle{cycle_idx:03d}_{_comparison_label(config)}"
    return (
        output_root / f"{stem}.json",
        output_root / f"{stem}.nc",
        output_root / f"{stem}.png",
    )


def main():
    from fourdenvar.cycling_fourdenvar import build_cycle_prior, build_cycle_prior_native

    parser = argparse.ArgumentParser(description="Compare dilution compression effects on Hx.")
    parser.add_argument("--config", required=True, help="Path to the YAML config.")
    parser.add_argument("--cycle", type=int, default=1, help="1-based cycle index to inspect.")
    parser.add_argument("--dilution-dir", help="Optional override for the raw dilution directory.")
    parser.add_argument("--output-json", help="Optional JSON output path override.")
    parser.add_argument("--output-nc", help="Optional NetCDF output path override.")
    parser.add_argument("--output-png", help="Optional PNG output path override.")
    args = parser.parse_args()

    config = prepare_config(load_config(args.config))
    n_time_steps = int(config.get("window_length", 1)) + max(0, args.cycle - 1) * int(
        config.get("cycle_interval", 1)
    )
    cycle_hours = resolve_cycle_hours(config, cycle_idx=args.cycle, n_time_steps=n_time_steps)

    grid = load_grid(config)
    raw_dilution = load_cycle_raw_dilution(config, cycle_hours, args.dilution_dir)
    prior_flux_grid = load_prior_flux_grid(config, grid)
    space_dilution = build_space_compressed_dilution(raw_dilution, config, grid, prior_flux_grid)
    time_dilution = build_time_compressed_dilution(raw_dilution, config)
    space_time_dilution = build_space_time_compressed_dilution(space_dilution, config)

    x_prior_native = build_cycle_prior_native(cycle_hours, config)
    x_prior = build_cycle_prior(cycle_hours, config)
    hx = compute_hx_paths(
        raw_dilution=raw_dilution,
        space_dilution=space_dilution,
        time_dilution=time_dilution,
        space_time_dilution=space_time_dilution,
        prior_flux_grid=prior_flux_grid,
        grid=grid,
        cycle_hours=cycle_hours,
        x_prior=x_prior,
        x_prior_native=x_prior_native,
        config=config,
    )

    default_json_path, default_nc_path, default_png_path = _default_output_paths(
        config, args.cycle
    )
    json_path = Path(args.output_json) if args.output_json else default_json_path
    nc_path = Path(args.output_nc) if args.output_nc else default_nc_path
    png_path = Path(args.output_png) if args.output_png else default_png_path

    obs_times = np.asarray(_as_data_array(raw_dilution).coords["obs_time"].values, dtype="datetime64[ns]")
    stations = np.asarray(_as_data_array(raw_dilution).coords["station"].values)
    metadata = {
        "config_path": str(Path(args.config).resolve()),
        "cycle": int(args.cycle),
        "cycle_hours": [int(hour) for hour in cycle_hours],
        "stations": [str(station) for station in stations.tolist()],
        "state_times": [str(pd.Timestamp(value)) for value in x_prior.time_coords],
        "json_path": str(json_path.resolve()),
        "nc_path": str(nc_path.resolve()),
        "png_path": str(png_path.resolve()),
    }
    write_hx_outputs(json_path, nc_path, metadata, hx, obs_times, stations)
    write_hx_plot(png_path, hx, cycle_hours=cycle_hours, stations=stations)

    print(json_path.resolve())
    print(nc_path.resolve())
    print(png_path.resolve())


if __name__ == "__main__":
    main()
