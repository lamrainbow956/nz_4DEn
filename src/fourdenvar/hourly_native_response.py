import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from construct_jacobian import build_hourly_native_response_for_cycle
from util_funcs import get_nc_files, stilt2dilution


def _as_data_array(dilution):
    if isinstance(dilution, xr.Dataset):
        if "dilution" in dilution.data_vars:
            return dilution["dilution"]
        if "foot" in dilution.data_vars:
            return dilution["foot"]
        return list(dilution.data_vars.values())[0]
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


def _concat_obs_blocks(blocks, time_coords):
    obs_coords = np.asarray([block.coords["obs_time"].values[0] for block in blocks], dtype="datetime64[ns]")
    stacked = xr.concat(blocks, dim="obs_time")
    return stacked.assign_coords(
        obs_time=obs_coords,
        time_values=(("obs_time", "time"), _stack_time_coords(time_coords)),
    )


def _cycle_timestep_hours(config):
    step = str(config.get("sub_daily_agg", config.get("obs_agg", "3h"))).strip().lower()
    if step.endswith("h"):
        step = step[:-1]
    try:
        hours = int(float(step))
    except ValueError:
        hours = 3
    return max(1, hours)


def _cycle_window_length(config):
    window_length = config.get("window_length")
    if window_length is not None:
        return int(window_length)
    timestep_hours = _cycle_timestep_hours(config)
    backward_periods = int(config.get("backward_periods", timestep_hours))
    return max(1, int(np.ceil(backward_periods / timestep_hours)))


def _obs_time_for_cycle_hour(cycle_hour, jacobian_start_date, config):
    timestep_hours = _cycle_timestep_hours(config)
    return np.datetime64(jacobian_start_date, "ns") + np.timedelta64((cycle_hour - 1) * timestep_hours, "h")


def load_cycle_raw_dilution(config, cycle_hours, jacobian_start_date, dilution_dir=None):
    default_dilution_dir = Path(config["input_dir"]) / "name" / "footprints"
    if dilution_dir is None:
        dilution_dir = default_dilution_dir
    else:
        dilution_dir = Path(dilution_dir)

    raw_members = []
    raw_time_coords = []
    for cycle_hour in cycle_hours:
        obs_time = pd.Timestamp(_obs_time_for_cycle_hour(cycle_hour, jacobian_start_date, config))
        time_str = obs_time.strftime("%Y%m%dT%H")
        dilution_path = dilution_dir / f"dilution_{time_str}.nc"
        if not dilution_path.exists():
            if dilution_dir != default_dilution_dir:
                raise FileNotFoundError(f"Raw dilution file not found in explicit dilution_dir: {dilution_path}")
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

        with xr.open_dataset(dilution_path) as ds:
            dilution = ds["foot"].fillna(0).load().transpose("obs_time", "station", "time", "lat", "lon")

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
            raise ValueError("Prior flux grid dimension does not match the native Jacobian grid size")
        expanded = np.zeros((flux_grid.sizes["time"],) + grid_indices.shape, dtype=float)
        for col, grid_idx in enumerate(unique_grid):
            expanded[:, grid_indices == grid_idx] = flux_grid.isel(grid=col).values[:, None]
        flux = xr.DataArray(
            expanded,
            dims=("time", "lat", "lon"),
            coords={"time": flux_grid["time"].values, "lat": grid["lat"].values, "lon": grid["lon"].values},
            name="NEE",
        )
    else:
        raise ValueError("Prior flux must be indexed either by (time, lat, lon) or (time, grid)")

    return flux * float(config.get("flux_scale", 1.0))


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
    region_ids = regidx[valid_region & valid_value].astype(int)
    if region_ids.size == 0:
        return numerators
    weights = flat_values[valid_region & valid_value]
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


def build_space_compressed_dilution(raw_dilution, grid, prior_flux_latlon, n_regions=None):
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


def build_prior_native_hourly(prior_flux_grid, grid, n_regions):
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
        coords={"time": prior_flux_grid["time"].values, "grid": np.arange(int(n_regions))},
        name="prior_native",
    )


def _state_time_lookup(state_times):
    return {np.datetime64(state_time, "ns"): idx for idx, state_time in enumerate(np.asarray(state_times, dtype="datetime64[ns]"))}


def _get_state_start_times_for_obs(obs_time, config):
    timestep_hours = _cycle_timestep_hours(config)
    lag_bins = _cycle_window_length(config)
    backward_periods = int(config.get("backward_periods", lag_bins * timestep_hours))
    start_time = np.datetime64(obs_time, "ns") - np.timedelta64(backward_periods, "h")
    return np.array(
        [start_time + np.timedelta64(idx * timestep_hours, "h") for idx in range(lag_bins)],
        dtype="datetime64[ns]",
    )


def build_space_native_local_h_full(space_dilution, prior_native_hourly, state_flux, state_times, config):
    dilution = build_hourly_native_response_for_cycle(space_dilution)
    time_values = np.asarray(dilution.coords["time_values"].values, dtype="datetime64[ns]")
    obs_times = np.asarray(dilution.coords["obs_time"].values, dtype="datetime64[ns]")
    state_lookup = _state_time_lookup(state_times)
    prior_lookup = _state_time_lookup(prior_native_hourly["time"].values)
    lag_bins = len(_get_state_start_times_for_obs(obs_times[0], config))
    n_grid = state_flux.shape[1]
    h_full = np.zeros((dilution.sizes["obs_time"], dilution.sizes["station"], lag_bins, n_grid), dtype=float)
    timestep_hours = _cycle_timestep_hours(config)

    for obs_idx, obs_time in enumerate(obs_times):
        state_starts = _get_state_start_times_for_obs(obs_time, config)
        hourly_times = time_values[obs_idx]
        for lag_idx, state_time in enumerate(state_starts):
            state_col = state_lookup.get(np.datetime64(state_time, "ns"))
            if state_col is None:
                continue
            native_state_flux = np.asarray(state_flux[state_col], dtype=float)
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
                        dilution.isel(obs_time=obs_idx, station=station_idx, time=member_idx, grid=slice(None)).values
                        * prior_native_hourly.isel(time=prior_idx).values
                    )
                h_full[obs_idx, station_idx, lag_idx, :] = np.divide(
                    numerator,
                    native_state_flux,
                    out=np.zeros_like(numerator),
                    where=native_state_flux != 0.0,
                )
    return h_full


def build_hourly_native_response_source_for_cycle(
    config,
    cycle_hours,
    jacobian_start_date,
    native_state_flux,
    state_times,
    dilution_dir=None,
):
    grid = load_grid(config)
    prior_flux_grid = load_prior_flux_grid(config, grid)
    raw_dilution = load_cycle_raw_dilution(
        config=config,
        cycle_hours=cycle_hours,
        jacobian_start_date=jacobian_start_date,
        dilution_dir=dilution_dir,
    )
    n_native = native_state_flux.shape[1]
    space_dilution = build_space_compressed_dilution(
        raw_dilution=raw_dilution,
        grid=grid,
        prior_flux_latlon=prior_flux_grid,
        n_regions=n_native,
    )
    prior_native_hourly = build_prior_native_hourly(prior_flux_grid, grid, n_native)
    return build_space_native_local_h_full(
        space_dilution=space_dilution,
        prior_native_hourly=prior_native_hourly,
        state_flux=native_state_flux,
        state_times=state_times,
        config=config,
    )
