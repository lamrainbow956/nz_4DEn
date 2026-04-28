#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Post-process inversion output.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import os
import pandas as pd
import xarray as xr
# Import custom modules
from construct_jacobian import resolve_jacobian_path
from data.obs_preprocessor import ObsPreprocessor
from utils.regional_aggregation import aggregate_flux_to_regions, get_regional_aggregation_config
from util_funcs import mole_fraction_to_concentration, save
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def _resolve_run_data_dir(config):
    """
    Resolve the run-scoped directory containing NetCDF outputs.
    """
    output_dir = config['output_dir']
    name = config.get('name', '')
    test_path = os.path.join(output_dir, name, 'prior_flux.nc') if name else None
    if name and os.path.exists(test_path):
        return os.path.join(output_dir, name)
    return output_dir


def _resolve_target_lat_lon_grid(config, default_grid):
    """
    Resolve the lat/lon target grid for post-processed flux outputs.
    """
    if not config.get('use_regional_aggregation', False):
        return default_grid

    input_dir = config.get('input_dir', '')
    grid_file = config.get('prior_flux_grid_file') or config.get('grid_file') or 'grid.nc'
    grid_path = os.path.join(input_dir, 'grid', grid_file)
    if not os.path.exists(grid_path):
        return default_grid
    return xr.open_dataset(grid_path)


def _apply_target_land_mask(dataset, target_grid):
    """
    Mask ocean cells after mapping onto the target lat/lon grid.
    """
    if 'land' not in target_grid.variables:
        return dataset
    return dataset.where(target_grid['land'] == 1)


def _map_landcell_flux_to_lat_lon(dataset, target_grid):
    """
    Map a land-cell ordered [time, grid] or [grid] dataset back to target lat/lon.
    """
    land_mask = target_grid['land'].values == 1
    n_land = int(np.sum(land_mask))
    var_list = []

    for var in dataset.data_vars:
        values = dataset[var].values
        if values.shape[-1] != n_land:
            raise ValueError(
                f"Grid length {values.shape[-1]} does not match target land-cell count {n_land}"
            )

        if values.ndim == 2:
            mapped = np.full((values.shape[0],) + land_mask.shape, np.nan, dtype=float)
            for time_index in range(values.shape[0]):
                mapped[time_index][land_mask] = values[time_index]
            var_da = xr.DataArray(
                mapped,
                dims=('time', 'lat', 'lon'),
                coords={
                    'time': dataset['time'].values,
                    'lat': target_grid['lat'].values,
                    'lon': target_grid['lon'].values,
                },
            )
        elif values.ndim == 1:
            mapped = np.full(land_mask.shape, np.nan, dtype=float)
            mapped[land_mask] = values
            var_da = xr.DataArray(
                mapped,
                dims=('lat', 'lon'),
                coords={
                    'lat': target_grid['lat'].values,
                    'lon': target_grid['lon'].values,
                },
            )
        else:
            raise ValueError(f"Unsupported dataset rank for land-cell mapping: {values.ndim}")

        var_list.append(var_da.to_dataset(name=var))

    return xr.merge(var_list)


def _regrid_lat_lon_flux_to_target(dataset, target_grid):
    """
    Regrid a lat/lon flux dataset onto the target lat/lon grid using nearest neighbor.
    """
    if (
        np.array_equal(dataset['lat'].values, target_grid['lat'].values)
        and np.array_equal(dataset['lon'].values, target_grid['lon'].values)
    ):
        return _apply_target_land_mask(dataset, target_grid)

    regridded = dataset.interp(
        lat=target_grid['lat'].values,
        lon=target_grid['lon'].values,
        method='nearest',
    )
    return _apply_target_land_mask(regridded, target_grid)


def _convert_flux_dataset_to_target_lat_lon(dataset, target_grid):
    """
    Convert a flux dataset from grid/landcell/regional outputs onto target lat/lon.
    """
    if 'lat' in dataset.dims and 'lon' in dataset.dims:
        return _regrid_lat_lon_flux_to_target(dataset, target_grid)

    if 'grid' not in dataset.dims:
        raise ValueError("Flux dataset must contain either lat/lon or grid dimensions")

    land_mask = target_grid['land'].values == 1 if 'land' in target_grid.variables else None
    n_land = int(np.sum(land_mask)) if land_mask is not None else 0
    n_unique_grid = len(np.unique(target_grid['grididx'].data[~np.isnan(target_grid['grididx'].data)]))
    n_grid = dataset.sizes['grid']

    if land_mask is not None and n_grid == n_land:
        return _map_landcell_flux_to_lat_lon(dataset, target_grid)
    if n_grid == n_unique_grid:
        return _apply_target_land_mask(grid_to_lat_lon_coords(dataset, target_grid), target_grid)

    raise ValueError(
        f"Cannot map grid dataset of length {n_grid} onto target grid "
        f"(land cells={n_land}, unique grididx={n_unique_grid})"
    )


def _summarize_flux_products(dataset):
    """
    Build daily and monthly summary datasets from a lat/lon flux time series.
    """
    if 'time' not in dataset.dims:
        return dataset, dataset

    dataset_time_sorted = dataset
    if np.issubdtype(dataset['time'].dtype, np.datetime64):
        dataset_time_sorted = dataset.sortby('time')

    if 't' in dataset.coords:
        daily = dataset_time_sorted.groupby('t').mean()
    elif np.issubdtype(dataset_time_sorted['time'].dtype, np.datetime64):
        daily = dataset_time_sorted.resample(time='1D').mean()
    else:
        daily = dataset_time_sorted

    monthly = dataset_time_sorted.mean('time')
    return daily, monthly


def _target_grid_indices(grid):
    """
    Return the ordered list of valid grid indices from a target grid definition.
    """
    unique_indices = np.unique(grid['grididx'].data[~np.isnan(grid['grididx'].data)])
    return unique_indices.astype(int)


def _lat_lon_to_grid_timeseries(dataset, grid):
    """
    Convert a lat/lon dataset into ordered [time, grid] or [grid] values.
    """
    flat_grididx = grid['grididx'].data.reshape(-1)
    unique_indices = _target_grid_indices(grid)
    var_list = []
    coords = {'grid': unique_indices}

    if 'time' in dataset.dims:
        coords['time'] = dataset['time'].data

    for var in dataset.data_vars:
        values = dataset[var].data
        flat_values = values.reshape((values.shape[0], -1)) if 'time' in dataset[var].dims else values.reshape(-1)

        grouped = []
        for grid_idx in unique_indices:
            mask = flat_grididx == grid_idx
            if 'time' in dataset[var].dims:
                grouped.append(np.nanmean(flat_values[:, mask], axis=1))
            else:
                grouped.append(np.nanmean(flat_values[mask]))

        grouped_array = np.stack(grouped, axis=-1) if 'time' in dataset[var].dims else np.asarray(grouped)
        dims = ('time', 'grid') if 'time' in dataset[var].dims else ('grid',)
        var_list.append(xr.DataArray(grouped_array, dims=dims, coords=coords).to_dataset(name=var))

    return xr.merge(var_list)


def _convert_dataset_to_target_grid(dataset, target_grid):
    """
    Convert a flux or SD dataset to ordered target-grid coordinates.
    """
    if 'grid' in dataset.dims and dataset.sizes['grid'] == len(_target_grid_indices(target_grid)):
        if 'grid' in dataset.coords:
            target_indices = xr.DataArray(_target_grid_indices(target_grid), dims=('grid',))
            try:
                return dataset.sel(grid=target_indices)
            except Exception:
                pass
        return dataset

    lat_lon_dataset = _convert_flux_dataset_to_target_lat_lon(dataset, target_grid)
    return _lat_lon_to_grid_timeseries(lat_lon_dataset, target_grid)


def _native_region_map_from_target_grid(target_grid):
    """
    Build a native region map in the target-grid land-cell index space.
    """
    land_mask = target_grid['land'].values == 1 if 'land' in target_grid.variables else ~np.isnan(target_grid['grididx'].values)
    flat_regidx = target_grid['regidx'].values[land_mask]
    flat_grididx = target_grid['grididx'].values[land_mask].astype(int)
    grid_to_position = {grid_id: pos for pos, grid_id in enumerate(_target_grid_indices(target_grid))}

    region_map = {}
    for region_id in np.unique(flat_regidx[~np.isnan(flat_regidx)]).astype(int):
        member_grid_ids = np.unique(flat_grididx[flat_regidx == region_id])
        region_map[int(region_id)] = np.array(
            [grid_to_position[grid_id] for grid_id in member_grid_ids if grid_id in grid_to_position],
            dtype=int,
        )
    return len(region_map), region_map


def _project_flux_to_native_region_space(flux_dataset, target_grid, jacobian_grid_coords, aggregation_method='mean'):
    """
    Project land-cell fluxes onto the full native-region Jacobian space.
    Missing native regions remain zero.
    """
    land_mask = target_grid['land'].values == 1 if 'land' in target_grid.variables else ~np.isnan(target_grid['grididx'].values)
    flat_regidx = target_grid['regidx'].values[land_mask]
    flat_grididx = target_grid['grididx'].values[land_mask].astype(int)
    valid_region_ids = np.unique(flat_regidx[~np.isnan(flat_regidx)]).astype(int)
    jacobian_grid_coords = np.asarray(jacobian_grid_coords).astype(int)
    grid_to_position = {grid_id: pos for pos, grid_id in enumerate(_target_grid_indices(target_grid))}

    if not set(valid_region_ids).issubset(set(jacobian_grid_coords)):
        return None

    flux_values = flux_dataset['NEE'].data
    projected = np.zeros((flux_values.shape[0], len(jacobian_grid_coords)), dtype=float)
    for region_id in valid_region_ids:
        member_grid_ids = np.unique(flat_grididx[flat_regidx == region_id])
        member_indices = [grid_to_position[grid_id] for grid_id in member_grid_ids if grid_id in grid_to_position]
        if len(member_indices) == 0:
            continue
        jac_column = np.where(jacobian_grid_coords == region_id)[0]
        if len(jac_column) == 0:
            continue
        if aggregation_method == 'sum':
            projected[:, jac_column[0]] = np.sum(flux_values[:, member_indices], axis=1)
        elif aggregation_method == 'mean':
            projected[:, jac_column[0]] = np.mean(flux_values[:, member_indices], axis=1)
        else:
            raise ValueError(f"Unknown aggregation_method: {aggregation_method}")

    return xr.Dataset(
        {'NEE': (['time', 'grid'], projected)},
        coords={'time': flux_dataset['time'].data, 'grid': jacobian_grid_coords},
    )


def _match_flux_to_jacobian_grid(flux_dataset, jacobian, config, target_grid):
    """
    Adapt flux datasets to the Jacobian column space when regional aggregation is active.
    """
    if flux_dataset.sizes['grid'] == jacobian.sizes['grid']:
        return flux_dataset

    if not config.get('use_regional_aggregation', False):
        raise ValueError(
            f"Flux grid length {flux_dataset.sizes['grid']} does not match Jacobian grid length {jacobian.sizes['grid']}"
        )

    aggregation_method = config.get('flux_aggregation_method', 'mean')
    native_projected = _project_flux_to_native_region_space(
        flux_dataset,
        target_grid,
        jacobian['grid'].data,
        aggregation_method=aggregation_method,
    )
    if native_projected is not None:
        return native_projected

    native_n_regions, native_region_map = _native_region_map_from_target_grid(target_grid)
    flux_values = flux_dataset['NEE'].data
    if native_n_regions == jacobian.sizes['grid']:
        native_flux = aggregate_flux_to_regions(
            flux_values,
            native_region_map,
            native_n_regions,
            aggregation_method=aggregation_method,
        )
        return xr.Dataset(
            {'NEE': (['time', 'grid'], native_flux)},
            coords={'time': flux_dataset['time'].data, 'grid': np.arange(native_n_regions)},
        )

    custom_n_regions, custom_region_map, _ = get_regional_aggregation_config(config)
    if custom_n_regions == jacobian.sizes['grid']:
        custom_flux = aggregate_flux_to_regions(
            flux_values,
            custom_region_map,
            custom_n_regions,
            aggregation_method=aggregation_method,
        )
        return xr.Dataset(
            {'NEE': (['time', 'grid'], custom_flux)},
            coords={'time': flux_dataset['time'].data, 'grid': np.arange(custom_n_regions)},
        )

    raise ValueError(
        f"Unable to align flux grid length {flux_dataset.sizes['grid']} with Jacobian grid length {jacobian.sizes['grid']}"
    )


def _build_simulated_observation_dataset(values, observation_template):
    """
    Create an observation-space dataset with dat_X and dat_C.
    """
    dataset = xr.Dataset(
        {
            'dat_X': (['station', 'obs_time'], values),
        },
        coords={
            'station': observation_template['station'].data,
            'obs_time': observation_template['obs_time'].data,
        },
    )
    if 'pressure' in observation_template and 'temperature' in observation_template:
        dataset['dat_C'] = mole_fraction_to_concentration(dataset['dat_X'], observation_template)
    return dataset


def _parse_step_hours(step):
    step_str = str(step).strip().lower()
    if step_str.endswith("h"):
        step_str = step_str[:-1]
    return max(1, int(float(step_str)))


def _compute_cycle_hours(cycle_idx, config, n_time_steps):
    window_length = config.get("window_length", 6)
    cycle_interval = config.get("cycle_interval", 2)
    start_step = (cycle_idx - 1) * cycle_interval + 1
    end_step = min(start_step + window_length - 1, n_time_steps)
    return list(range(start_step, end_step + 1))


def _build_observation_dataset(values, station_coords, obs_time_coords):
    return xr.Dataset(
        {
            "dat_X": (["station", "obs_time"], values),
        },
        coords={
            "station": station_coords,
            "obs_time": obs_time_coords,
        },
    )


def _diagnostics_source_path(diagnostics):
    """
    Return the explicit cycle-diagnostics source label when present.
    """
    if "late_temporal_source_path" not in diagnostics:
        return None

    value = np.asarray(diagnostics["late_temporal_source_path"].values)
    if value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip()


def _save_hourly_native_cycle_diagnostic_observation_products(config, observation_template):
    """
    Stitch observation-space products from cycle diagnostics that explicitly
    identify the hourly-native source path.
    """

    data_dir = _resolve_run_data_dir(config)
    cycle_dirs = sorted(
        [
            path for path in os.listdir(data_dir)
            if path.startswith("cycle_") and os.path.isdir(os.path.join(data_dir, path))
        ]
    )
    if not cycle_dirs:
        return False

    n_station = int(observation_template.sizes.get("station", 0))
    n_obs_time = int(observation_template.sizes.get("obs_time", 0))
    if n_station <= 0 or n_obs_time <= 0:
        return False

    obs_time_values = pd.to_datetime(observation_template["obs_time"].data)
    station_values = observation_template["station"].data
    step_hours = _parse_step_hours(config.get("sub_daily_agg", config.get("obs_agg", "1h")))

    aggregated = {
        "observations": {},
        "true_observations": {},
        "prior_observations": {},
        "post_observations": {},
    }

    for cycle_name in cycle_dirs:
        diag_path = os.path.join(data_dir, cycle_name, "diagnostics.nc")
        if not os.path.exists(diag_path):
            continue
        cycle_idx = int(cycle_name.split("_")[-1])
        cycle_hours = _compute_cycle_hours(cycle_idx, config, n_obs_time)
        bucket_ids = sorted({(int(hour) - 1) // step_hours for hour in cycle_hours})
        if not bucket_ids:
            continue

        with xr.open_dataset(diag_path) as diagnostics:
            required = ("y_obs", "y_prior", "y_posterior")
            if not all(name in diagnostics for name in required):
                continue
            if _diagnostics_source_path(diagnostics) != "hourly_native_response":
                continue

            cycle_values = {
                "observations": np.asarray(diagnostics["y_obs"].values, dtype=float),
                "true_observations": np.asarray(diagnostics["y_obs"].values, dtype=float),
                "prior_observations": np.asarray(diagnostics["y_prior"].values, dtype=float),
                "post_observations": np.asarray(diagnostics["y_posterior"].values, dtype=float),
            }

        expected_size = len(bucket_ids) * n_station
        if any(values.size != expected_size for values in cycle_values.values()):
            continue

        for output_name, values in cycle_values.items():
            reshaped = values.reshape(len(bucket_ids), n_station)
            for row_idx, bucket_id in enumerate(bucket_ids):
                end_idx = min((bucket_id + 1) * step_hours - 1, len(obs_time_values) - 1)
                timestamp = obs_time_values[end_idx]
                aggregated[output_name].setdefault(timestamp, []).append(reshaped[row_idx])

    if not aggregated["post_observations"]:
        return False

    stitched_times = sorted(aggregated["post_observations"].keys())
    for output_name, values_by_time in aggregated.items():
        stitched_values = np.stack(
            [
                np.mean(np.stack(values_by_time[timestamp], axis=0), axis=0)
                for timestamp in stitched_times
            ],
            axis=1,
        )
        dataset = _build_observation_dataset(
            stitched_values,
            station_coords=station_values,
            obs_time_coords=np.array(stitched_times, dtype="datetime64[ns]"),
        )
        save(dataset, output_name, config)

    return True


def _compute_model_observations(jacobian, flux_dataset):
    """
    Compute simulated observations from a 4D Jacobian and flux dataset.
    """
    H = np.nan_to_num(jacobian['H'].data, nan=0.0)
    flux = flux_dataset['NEE'].data
    n_obs_time, n_station, n_lags, _ = H.shape
    n_flux_time = flux.shape[0]

    flux_times = flux_dataset.coords.get('time')
    jac_obs_times = jacobian.coords.get('obs_time')
    use_time_alignment = (
        flux_times is not None
        and jac_obs_times is not None
        and np.issubdtype(np.asarray(flux_times.values).dtype, np.datetime64)
        and np.issubdtype(np.asarray(jac_obs_times.values).dtype, np.datetime64)
    )

    if use_time_alignment:
        flux_time_values = np.asarray(flux_times.values).astype('datetime64[ns]')
        jac_obs_time_values = np.asarray(jac_obs_times.values).astype('datetime64[ns]')
        flux_time_to_index = {timestamp: idx for idx, timestamp in enumerate(flux_time_values)}
        if len(flux_time_values) >= 2:
            step = flux_time_values[1] - flux_time_values[0]
        elif len(jac_obs_time_values) >= 2:
            step = jac_obs_time_values[1] - jac_obs_time_values[0]
        else:
            step = np.timedelta64(0, 'ns')
    else:
        obs_to_flux_ratio = max(1, int(round(n_obs_time / n_flux_time))) if n_flux_time else 1

    simulated = np.zeros((n_station, n_obs_time), dtype=float)
    for obs_idx in range(n_obs_time):
        for station_idx in range(n_station):
            for lag_idx in range(n_lags):
                if use_time_alignment:
                    flux_timestamp = jac_obs_time_values[obs_idx] - lag_idx * step
                    flux_time_idx = flux_time_to_index.get(flux_timestamp)
                    if flux_time_idx is None:
                        continue
                else:
                    flux_obs_idx = obs_idx - lag_idx
                    if flux_obs_idx < 0:
                        continue
                    flux_time_idx = flux_obs_idx // obs_to_flux_ratio
                    if flux_time_idx >= n_flux_time:
                        continue
                simulated[station_idx, obs_idx] += np.sum(
                    H[obs_idx, station_idx, lag_idx, :] * flux[flux_time_idx, :]
                )
    return simulated


def _save_observation_products(config, grid):
    """
    Save observations.nc and true/prior/post simulated observations when inputs exist.
    """
    data_dir = _resolve_run_data_dir(config)
    if not os.path.exists(os.path.join(data_dir, 'prior_flux.nc')):
        return False

    try:
        observation_template = ObsPreprocessor(config).load_observations().load()
    except Exception:
        return False

    if 'obs_time' not in observation_template.dims or 'station' not in observation_template.dims:
        return False

    if _save_hourly_native_cycle_diagnostic_observation_products(config, observation_template):
        return True

    try:
        jacobian_path = resolve_jacobian_path(config)
    except Exception:
        return False
    if not os.path.exists(jacobian_path):
        return False

    with xr.open_dataset(jacobian_path) as jacobian_source:
        jacobian = jacobian_source.load()

    obs_time = pd.to_datetime(observation_template['obs_time'].data)
    jac_obs_time = pd.to_datetime(jacobian['obs_time'].data)
    observation_template = observation_template.assign_coords(obs_time=obs_time)
    jacobian = jacobian.assign_coords(obs_time=jac_obs_time)

    aligned_observations = observation_template.reindex(
        station=jacobian['station'].data,
        obs_time=jacobian['obs_time'].data,
    )
    save(aligned_observations, 'observations', config)

    target_grid = _resolve_target_lat_lon_grid(config, grid)
    flux_paths = {
        'prior_observations': os.path.join(data_dir, 'prior_flux.nc'),
        'post_observations': os.path.join(data_dir, 'post_flux.nc')
        if os.path.exists(os.path.join(data_dir, 'post_flux.nc'))
        else os.path.join(data_dir, 'post_flux_combined.nc'),
    }
    if os.path.exists(os.path.join(data_dir, 'true_flux.nc')):
        flux_paths['true_observations'] = os.path.join(data_dir, 'true_flux.nc')

    try:
        for output_name, flux_path in flux_paths.items():
            if not os.path.exists(flux_path):
                continue
            with xr.open_dataset(flux_path) as flux_source:
                flux_grid = _convert_dataset_to_target_grid(flux_source.load(), target_grid)
            flux_grid = _match_flux_to_jacobian_grid(flux_grid, jacobian, config, target_grid)
            simulated = _compute_model_observations(jacobian, flux_grid)
            save(_build_simulated_observation_dataset(simulated, aligned_observations), output_name, config)
    finally:
        if target_grid is not grid:
            target_grid.close()

    return True


def _covariance_outputs_exist(data_dir):
    """
    Check whether both prior and posterior covariance inputs are available.
    """
    required = [
        'prior_error_cov_daily.nc',
        'prior_error_cov_monthly.nc',
        'post_error_cov_daily.nc',
        'post_error_cov_monthly.nc',
    ]
    return all(os.path.exists(os.path.join(data_dir, filename)) for filename in required)


def _sd_outputs_exist(data_dir):
    """
    Check whether both prior and posterior SD inputs are available.
    """
    required = [
        'prior_error_sd_daily.nc',
        'prior_error_sd_monthly.nc',
        'post_error_sd_daily.nc',
        'post_error_sd_monthly.nc',
    ]
    return all(os.path.exists(os.path.join(data_dir, filename)) for filename in required)


# -----------------------------------------------------------------------------
def grid_to_lat_lon_coords(x, grid):
    """
    Convert grid coords to lat/lon coords
    """
    unique_indices = np.unique(grid['grididx'].data[~np.isnan(grid['grididx'].data)])
    unique_indices = unique_indices.astype(int)
    index_mapping = {orig_idx: mapped_idx for mapped_idx, orig_idx in enumerate(unique_indices)}
    var_list = []
    if 'time' in x.coords:
        for var in x.data_vars:
            x_grid_list = []
            for time in x['time'].data:
                key = x[var].sel(time=time).data
                
                # 检查 key 的长度是否与 unique_indices 的长度匹配
                if len(key) != len(unique_indices):
                    raise ValueError(f"key length {len(key)} does not match number of unique indices {len(unique_indices)}")
                
                # 创建映射后的索引数组
                flat_grid_idx = grid['grididx'].data.ravel()
                # 对于每个 grid['grididx'] 中的值，查找其在 key 中的对应位置
                # 如果值不存在于映射中，说明是 NaN 或无效值，需要特殊处理
                mapped_indices = np.full(flat_grid_idx.shape, -1, dtype=int)
                
                for orig_idx in unique_indices:
                    mask = (flat_grid_idx == orig_idx)
                    mapped_indices[mask] = index_mapping[orig_idx]
                
                # 检查是否有未映射的索引（即在 grid['grididx'] 中但不在 unique_indices 中的值）
                if (mapped_indices == -1).any():
                    invalid_values = np.unique(flat_grid_idx[mapped_indices == -1])
                    raise ValueError(f"Found invalid indices in grid['grididx']: {invalid_values}")
                
                x_grid = key[mapped_indices].reshape(grid['grididx'].data.shape)
                x_grid = xr.DataArray(data=x_grid,
                                      dims=grid['grididx'].dims, 
                                      coords=grid['grididx'].coords) * grid['land']
                x_grid_list.append(x_grid)
            var_list.append(xr.concat(x_grid_list, dim='time').to_dataset(name=var))
        DataArray = xr.merge(var_list)
        DataArray = DataArray.assign_coords(**{'time': x['time']})
    else:
        for var in x.data_vars:
            key = x[var].data
            
            # 检查 key 的长度是否与 unique_indices 的长度匹配
            if len(key) != len(unique_indices):
                raise ValueError(f"key length {len(key)} does not match number of unique indices {len(unique_indices)}")
            
            # 创建映射后的索引数组
            flat_grid_idx = grid['grididx'].data.ravel()
            mapped_indices = np.full(flat_grid_idx.shape, -1, dtype=int)
            
            for orig_idx in unique_indices:
                mask = (flat_grid_idx == orig_idx)
                mapped_indices[mask] = index_mapping[orig_idx]
            
            # 检查是否有未映射的索引
            if (mapped_indices == -1).any():
                invalid_values = np.unique(flat_grid_idx[mapped_indices == -1])
                raise ValueError(f"Found invalid indices in grid['grididx']: {invalid_values}")
            
            x_grid = key[mapped_indices].reshape(grid['grididx'].data.shape)
            x_grid = xr.DataArray(data=x_grid,
                                  dims=grid['grididx'].dims, 
                                  coords=grid['grididx'].coords) * grid['land']
            var_list.append(x_grid.to_dataset(name=var))
        DataArray = xr.merge(var_list)
    return DataArray


def flux_to_lat_lon(config, grid):
    """
    Output flux on latitude-longitude grid
    """
    data_dir = _resolve_run_data_dir(config)
    target_grid = _resolve_target_lat_lon_grid(config, grid)

    # Prior flux
    prior_flux = xr.open_dataset(os.path.join(data_dir, 'prior_flux.nc'))
    prior_flux_lat_lon = _convert_flux_dataset_to_target_lat_lon(prior_flux, target_grid)
    prior_flux_daily_lat_lon, prior_flux_monthly_lat_lon = _summarize_flux_products(prior_flux_lat_lon)
    save(prior_flux_lat_lon, 'prior_flux_lat_lon', config)
    save(prior_flux_daily_lat_lon, 'prior_flux_daily_lat_lon', config)
    save(prior_flux_monthly_lat_lon, 'prior_flux_monthly_lat_lon', config)
    # Posterior flux
    # Check if post_flux.nc exists, otherwise use post_flux_combined.nc (for cycling mode)
    post_flux_path = os.path.join(data_dir, 'post_flux.nc')
    if not os.path.exists(post_flux_path):
        post_flux_path = os.path.join(data_dir, 'post_flux_combined.nc')
    post_flux = xr.open_dataset(post_flux_path)
    post_flux_lat_lon = _convert_flux_dataset_to_target_lat_lon(post_flux, target_grid)
    post_flux_daily_lat_lon, post_flux_monthly_lat_lon = _summarize_flux_products(post_flux_lat_lon)
    save(post_flux_lat_lon, 'post_flux_lat_lon', config)
    save(post_flux_daily_lat_lon, 'post_flux_daily_lat_lon', config)
    save(post_flux_monthly_lat_lon, 'post_flux_monthly_lat_lon', config)
    # True flux
    if config['biosynthType'] != 'None':
        true_flux = xr.open_dataset(os.path.join(data_dir, 'true_flux.nc'))
        true_flux_lat_lon = _convert_flux_dataset_to_target_lat_lon(true_flux, target_grid)
        true_flux_daily_lat_lon, true_flux_monthly_lat_lon = _summarize_flux_products(true_flux_lat_lon)
        save(true_flux_lat_lon, 'true_flux_lat_lon', config)
        save(true_flux_daily_lat_lon, 'true_flux_daily_lat_lon', config)
        save(true_flux_monthly_lat_lon, 'true_flux_monthly_lat_lon', config)
    if target_grid is not grid:
        target_grid.close()
        
def calc_flux_sd(config):
    """
    Output flux standard deviation
    """
    # Determine output directory - files may be in output_dir or output_dir/name/
    output_dir = config['output_dir']
    name = config.get('name', '')

    # Check if files are in a subdirectory
    test_path = os.path.join(output_dir, name, 'prior_flux.nc') if name else None
    if name and os.path.exists(test_path):
        data_dir = os.path.join(output_dir, name)
    else:
        data_dir = output_dir

    # Prior flux standard deviation
    prior_flux = xr.open_dataset(os.path.join(data_dir, 'prior_flux.nc'))
    prior_error_cov_daily = xr.open_dataset(os.path.join(data_dir, 'prior_error_cov_daily.nc'))
    prior_error_cov_monthly = xr.open_dataset(os.path.join(data_dir, 'prior_error_cov_monthly.nc'))
    prior_error_sd_daily = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'grid'],
                     np.array([np.sqrt(np.diag(prior_error_cov_daily.sel(time=time)['B'].data))
                               for time in prior_error_cov_daily['time'].data]))),
        coords=dict(
            time = (['time'], pd.to_datetime(prior_error_cov_daily['time'].data)),
            grid=(['grid'], prior_flux['grid'].data)))
    prior_error_sd_monthly = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['grid'], np.sqrt(np.diag(prior_error_cov_monthly['B'].data)))),
        coords=dict(
            grid=(['grid'], prior_flux['grid'].data)))
    save(prior_error_sd_daily, 'prior_error_sd_daily', config)
    save(prior_error_sd_monthly, 'prior_error_sd_monthly', config)
    # Posterior flux standard deviation
    # Check if post_flux.nc exists, otherwise use post_flux_combined.nc (for cycling mode)
    post_flux_path = os.path.join(data_dir, 'post_flux.nc')
    if not os.path.exists(post_flux_path):
        post_flux_path = os.path.join(data_dir, 'post_flux_combined.nc')
    post_flux = xr.open_dataset(post_flux_path)
    post_error_cov_daily = xr.open_dataset(os.path.join(data_dir, 'post_error_cov_daily.nc'))
    post_error_cov_monthly = xr.open_dataset(os.path.join(data_dir, 'post_error_cov_monthly.nc'))
    post_error_sd_daily = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'grid'], 
                     np.array([np.sqrt(np.nan_to_num(np.diag(post_error_cov_daily.sel(time=time)['A'].data))) 
                               for time in post_error_cov_daily['time'].data]))),
        coords=dict(
            time = (['time'], pd.to_datetime(post_error_cov_daily['time'].data)),
            grid=(['grid'], post_flux['grid'].data)))
    post_error_sd_monthly = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['grid'], np.sqrt(np.diag(post_error_cov_monthly['A'].data)))),
        coords=dict(
            grid=(['grid'], post_flux['grid'].data)))
    save(post_error_sd_daily, 'post_error_sd_daily', config)
    save(post_error_sd_monthly, 'post_error_sd_monthly', config)
    
def flux_sd_to_lat_lon(config, grid):
    """
    Output flux standard deviation output on latitude-longitude grid
    """
    data_dir = _resolve_run_data_dir(config)
    target_grid = _resolve_target_lat_lon_grid(config, grid)

    prior_error_sd_daily = xr.open_dataset(os.path.join(data_dir, 'prior_error_sd_daily.nc'))
    prior_error_sd_monthly = xr.open_dataset(os.path.join(data_dir, 'prior_error_sd_monthly.nc'))

    prior_error_sd_daily_lat_lon = _convert_flux_dataset_to_target_lat_lon(prior_error_sd_daily, target_grid)
    prior_error_sd_monthly_lat_lon = _convert_flux_dataset_to_target_lat_lon(prior_error_sd_monthly, target_grid)
    save(prior_error_sd_daily_lat_lon, 'prior_error_sd_daily_lat_lon', config)
    save(prior_error_sd_monthly_lat_lon, 'prior_error_sd_monthly_lat_lon', config)
    # Posterior flux standard deviation
    post_error_sd_daily = xr.open_dataset(os.path.join(data_dir, 'post_error_sd_daily.nc'))
    post_error_sd_monthly = xr.open_dataset(os.path.join(data_dir, 'post_error_sd_monthly.nc'))

    post_error_sd_daily_lat_lon = _convert_flux_dataset_to_target_lat_lon(post_error_sd_daily, target_grid)
    post_error_sd_monthly_lat_lon = _convert_flux_dataset_to_target_lat_lon(post_error_sd_monthly, target_grid)
    save(post_error_sd_daily_lat_lon, 'post_error_sd_daily_lat_lon', config)
    save(post_error_sd_monthly_lat_lon, 'post_error_sd_monthly_lat_lon', config)

    prior_error_sd_daily.close()
    prior_error_sd_monthly.close()
    post_error_sd_daily.close()
    post_error_sd_monthly.close()
    if target_grid is not grid:
        target_grid.close()
    
def reg_coords(grid):
    """
    Calculate array of region coords
    """
    reg_coords = np.array([int(np.unique(grid['regidx'].where(grid['grididx']==g).data)[0]) 
                           for g in grid['grid'].data])
    return reg_coords
#def flux_to_reg(config, grid):
#    """
#   Output flux aggregated to regions
#    """
#    # Prior flux
#    prior_flux = xr.open_dataset(config['output_dir'] + 
#                                 f"{config['name']}/prior_flux.nc")
#    prior_flux_area = prior_flux * grid['gridarea']
#    prior_flux_area = prior_flux_area.assign_coords(reg=(['grid'], 
#                                                         reg_coords(grid)))
#    prior_flux_reg = prior_flux_area.groupby('reg').sum() / grid['regarea']
#    prior_flux_daily_reg = prior_flux_reg.groupby('t').mean()
#    prior_flux_monthly_reg = prior_flux_reg.mean('time')
#    save(prior_flux_reg, 'prior_flux_reg', config)
#    save(prior_flux_daily_reg, 'prior_flux_daily_reg', config)
#    save(prior_flux_monthly_reg, 'prior_flux_monthly_reg', config)
#    # Posterior flux
#    post_flux = xr.open_dataset(config['output_dir'] + 
#                                 f"{config['name']}/post_flux.nc")
#    post_flux_area = post_flux * grid['gridarea']
#    post_flux_area = post_flux_area.assign_coords(reg=(['grid'], 
#                                                       reg_coords(grid)))
#    post_flux_reg = post_flux_area.groupby('reg').sum() / grid['regarea']
#    post_flux_daily_reg = post_flux_reg.groupby('t').mean()
#    post_flux_monthly_reg = post_flux_reg.mean('time')
#    save(post_flux_reg, 'post_flux_reg', config)
#    save(post_flux_daily_reg, 'post_flux_daily_reg', config)
#    save(post_flux_monthly_reg, 'post_flux_monthly_reg', config)
#    # True flux
#    if config['biosynthType'] != 'None':
#        true_flux = xr.open_dataset(config['output_dir'] + 
#                                     f"{config['name']}/true_flux.nc")
#        true_flux_area = true_flux * grid['gridarea']
#        true_flux_area = true_flux_area.assign_coords(reg=(['grid'], 
#                                                           reg_coords(grid)))
#        true_flux_reg = true_flux_area.groupby('reg').sum() / grid['regarea']
#        true_flux_daily_reg = true_flux_reg.groupby('t').mean()
#        true_flux_monthly_reg = true_flux_reg.mean('time')
#        save(true_flux_reg, 'true_flux_reg', config)
#        save(true_flux_daily_reg, 'true_flux_daily_reg', config)
#        save(true_flux_monthly_reg, 'true_flux_monthly_reg', config)

def flux_to_reg(config, grid):
    """
    Output flux aggregated to regions
    """
    # Get unique region indices for regional detection
    unique_indices = np.unique(grid['grididx'].data[~np.isnan(grid['grididx'].data)])

    # Determine output directory - files may be in output_dir or output_dir/name/
    output_dir = config['output_dir']
    name = config.get('name', '')

    # Check if files are in a subdirectory
    test_path = os.path.join(output_dir, name, 'prior_flux.nc') if name else None
    if name and os.path.exists(test_path):
        data_dir = os.path.join(output_dir, name)
    else:
        data_dir = output_dir

    def process_flux_flux(flux_ds, name_prefix):
        """Helper function to process a single flux dataset"""
        # Check if flux is already regional
        n_grid_flux = flux_ds.sizes.get('grid', 0)
        is_regional_flux = n_grid_flux < len(unique_indices)

        if is_regional_flux:
            # Flux is already regional, just save it
            save(flux_ds, f'{name_prefix}_flux_reg', config)
            # Also save daily/monthly
            time_dim = None
            for dim in ['time', 't']:
                if dim in flux_ds.dims:
                    time_dim = dim
                    break
            if time_dim and 't' in flux_ds.coords:
                flux_daily = flux_ds.groupby('t').mean()
                flux_monthly = flux_ds.mean(dim='time')
            else:
                flux_daily = flux_ds
                flux_monthly = flux_ds
            save(flux_daily, f'{name_prefix}_flux_daily_reg', config)
            save(flux_monthly, f'{name_prefix}_flux_monthly_reg', config)
            return

        # Check if flux is in lat/lon format (needs regridding to grid)
        if 'lat' in flux_ds.dims and 'lon' in flux_ds.dims:
            # Flux is in lat/lon format - need to interpolate to grid
            print(f"    Regridding {name_prefix} flux from lat/lon to grid...")
            from scipy.interpolate import griddata

            # Get flux values and coordinates
            flux_vals = flux_ds['NEE'].values  # (time, lat, lon)
            flux_lat = flux_ds['lat'].values
            flux_lon = flux_ds['lon'].values
            n_time = flux_vals.shape[0]

            # Get target grid coordinates
            grid_lat = grid['lat'].values
            grid_lon = grid['lon'].values
            land = grid['land'].values if 'land' in grid else np.ones_like(grid['grididx'])

            # Create source points
            src_lat, src_lon = np.meshgrid(flux_lat, flux_lon, indexing='ij')
            src_points = np.column_stack([src_lat.ravel(), src_lon.ravel()])

            # Create target points
            tgt_lat, tgt_lon = np.meshgrid(grid_lat, grid_lon, indexing='ij')

            # Interpolate for each time step
            flux_on_grid = np.zeros((n_time, len(grid_lat), len(grid_lon)))
            for t in range(n_time):
                flux_on_grid[t] = griddata(
                    src_points, flux_vals[t].ravel(),
                    (tgt_lat, tgt_lon),
                    method='nearest'
                )

            # Apply land mask and flatten
            if land is not None:
                flux_on_grid = flux_on_grid[:, land > 0]

            # Create new dataset with grid dimension
            flux_ds = xr.Dataset(
                data_vars={'NEE': (['time', 'grid'], flux_on_grid)},
                coords={
                    'time': flux_ds['time'].values,
                    'grid': np.arange(flux_on_grid.shape[1])
                }
            )
            print(f"    Regridded {name_prefix} flux to grid shape: {flux_on_grid.shape}")

        # Full grid flux - aggregate to regions
        # Make sure grid dimension matches
        if 'grid' not in flux_ds.dims:
            print(f"    Warning: {name_prefix} flux missing grid dimension, skipping")
            return

        if flux_ds.sizes['grid'] != grid.sizes.get('grid', grid.sizes.get('lat', 0) * grid.sizes.get('lon', 0)):
            # Grid dimensions don't match - try to aggregate using available mapping
            print(f"    Warning: {name_prefix} flux grid size ({flux_ds.sizes['grid']}) != grid file, aggregating directly")
            # For regional mode, if flux is already on a different grid, aggregate directly using region_map
            region_map = config.get('region_map', None)
            n_regions = config.get('n_regions', 67)
            if region_map is None:
                from utils.regional_aggregation import get_regional_aggregation_config
                _, region_map, _ = get_regional_aggregation_config(config)

            # Aggregate using region map
            flux_vals = flux_ds['NEE'].values  # (time, grid)
            n_time = flux_vals.shape[0]
            flux_reg = np.zeros((n_time, n_regions))

            for reg_id, jac_indices in region_map.items():
                if len(jac_indices) > 0:
                    valid_indices = [i for i in jac_indices if i < flux_vals.shape[1]]
                    if valid_indices:
                        flux_reg[:, reg_id] = np.mean(flux_vals[:, valid_indices], axis=1)

            flux_ds_reg = xr.Dataset(
                data_vars={'NEE': (['time', 'grid'], flux_reg)},
                coords={
                    'time': flux_ds['time'].values,
                    'grid': np.arange(n_regions)
                }
            )
            save(flux_ds_reg, f'{name_prefix}_flux_reg', config)
            save(flux_ds_reg.groupby('t').mean() if 't' in flux_ds_reg.coords else flux_ds_reg, f'{name_prefix}_flux_daily_reg', config)
            save(flux_ds_reg.mean(dim='time'), f'{name_prefix}_flux_monthly_reg', config)
            return

        grid_area = grid['gridarea']
        grid_area['grid'] = flux_ds.grid
        flux_area = flux_ds * grid_area
        flux_area = flux_area.assign_coords(reg=(['grid'], reg_coords(grid)))
        flux_reg = flux_area.groupby('reg').sum() / grid['regarea']

        time_dim = None
        for dim in ['time', 't']:
            if dim in flux_reg.dims:
                time_dim = dim
                break

        if time_dim:
            flux_daily_reg = flux_reg.groupby(time_dim).mean()
            flux_monthly_reg = flux_reg.mean(dim='time')
        else:
            flux_daily_reg = flux_reg
            flux_monthly_reg = flux_reg

        save(flux_reg, f'{name_prefix}_flux_reg', config)
        save(flux_daily_reg, f'{name_prefix}_flux_daily_reg', config)
        save(flux_monthly_reg, f'{name_prefix}_flux_monthly_reg', config)


    # Process prior flux
    prior_flux = xr.open_dataset(os.path.join(data_dir, 'prior_flux.nc'))
    process_flux_flux(prior_flux, 'prior')

    # Process posterior flux
    # Check multiple possible locations for posterior flux:
    # 1. post_flux.nc (standard output)
    # 2. post_flux_combined.nc (cycling mode with multiple cycles combined)
    # 3. cycle_001/posterior_flux.nc (single cycle output)
    post_flux_path = os.path.join(data_dir, 'post_flux.nc')
    if not os.path.exists(post_flux_path):
        post_flux_path = os.path.join(data_dir, 'post_flux_combined.nc')
    if not os.path.exists(post_flux_path):
        # Try single cycle output
        cycle_dir = os.path.join(data_dir, 'cycle_001')
        if os.path.exists(cycle_dir):
            post_flux_path = os.path.join(cycle_dir, 'posterior_flux.nc')

    if os.path.exists(post_flux_path):
        post_flux = xr.open_dataset(post_flux_path)
        process_flux_flux(post_flux, 'post')
    else:
        print(f'  Warning: posterior flux file not found, skipping post processing')
        return

    # Process true flux if biosynthType is not 'None'
    if config['biosynthType'] != 'None':
        true_flux = xr.open_dataset(os.path.join(data_dir, 'true_flux.nc'))
        process_flux_flux(true_flux, 'true')

def flux_cov_to_reg(config, grid):
    """
    Output flux uncertainty covariance aggregated to regions
    """
    # Skip for regional mode - covariance files don't exist
    use_regional = config.get('use_regional_aggregation', False)
    if use_regional:
        print('...skipping flux_cov_to_reg for regional mode (covariance files not generated)')
        return

    # Prior flux uncertainties
    prior_error_cov_daily = xr.open_dataset(config['output_dir'] +
                                            f"{config['name']}/prior_error_cov_daily.nc")
    prior_error_cov_monthly = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/prior_error_cov_monthly.nc")
    prior_error_cov_daily_reg_list = []
    for t in range(0,len(prior_error_cov_daily['time'].data)):
        prior_error_cov_daily_reg_t = prior_error_cov_daily.isel(time=t)
        prior_error_cov_daily_reg_t['B'].data = np.diag(grid['gridarea'].data).dot(prior_error_cov_daily_reg_t['B'].data).dot(np.diag(grid['gridarea'].data))
        prior_error_cov_daily_reg_t = prior_error_cov_daily_reg_t.assign_coords(reg_1=(['grid_1'], reg_coords(grid)))
        prior_error_cov_daily_reg_t = prior_error_cov_daily_reg_t.assign_coords(reg_2=(['grid_2'], reg_coords(grid)))
        prior_error_cov_daily_reg_t = prior_error_cov_daily_reg_t.groupby('reg_1').sum().groupby('reg_2').sum()
        prior_error_cov_daily_reg_t['B'].data = np.diag(grid['regarea'].data**(-1)).dot(prior_error_cov_daily_reg_t['B'].data).dot(np.diag(grid['regarea'].data**(-1)))
        prior_error_cov_daily_reg_list.append(prior_error_cov_daily_reg_t)
    prior_error_cov_daily_reg = xr.concat(prior_error_cov_daily_reg_list, dim='time')
    save(prior_error_cov_daily_reg, 'prior_error_cov_daily_reg', config)
    prior_error_cov_monthly_reg = prior_error_cov_monthly.copy()
    prior_error_cov_monthly_reg['B'].data = np.diag(grid['gridarea'].data).dot(prior_error_cov_monthly_reg['B'].data).dot(np.diag(grid['gridarea'].data))
    prior_error_cov_monthly_reg = prior_error_cov_monthly_reg.assign_coords(reg_1=(['grid_1'], reg_coords(grid)))
    prior_error_cov_monthly_reg = prior_error_cov_monthly_reg.assign_coords(reg_2=(['grid_2'], reg_coords(grid)))
    prior_error_cov_monthly_reg = prior_error_cov_monthly_reg.groupby('reg_1').sum().groupby('reg_2').sum()
    prior_error_cov_monthly_reg['B'].data = np.diag(grid['regarea'].data**(-1)).dot(prior_error_cov_monthly_reg['B'].data).dot(np.diag(grid['regarea'].data**(-1)))
    save(prior_error_cov_monthly_reg, 'prior_error_cov_monthly_reg', config)
    # Posterior flux uncertainties
    post_error_cov_daily = xr.open_dataset(config['output_dir'] + 
                                            f"{config['name']}/post_error_cov_daily.nc")
    post_error_cov_monthly = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/post_error_cov_monthly.nc")
    post_error_cov_daily_reg_list = []
    for t in range(0,len(post_error_cov_daily['time'].data)):
        post_error_cov_daily_reg_t = post_error_cov_daily.isel(time=t)
        post_error_cov_daily_reg_t['A'].data = np.diag(grid['gridarea'].data).dot(post_error_cov_daily_reg_t['A'].data).dot(np.diag(grid['gridarea'].data))
        post_error_cov_daily_reg_t = post_error_cov_daily_reg_t.assign_coords(reg_1=(['grid_1'], reg_coords(grid)))
        post_error_cov_daily_reg_t = post_error_cov_daily_reg_t.assign_coords(reg_2=(['grid_2'], reg_coords(grid)))
        post_error_cov_daily_reg_t = post_error_cov_daily_reg_t.groupby('reg_1').sum().groupby('reg_2').sum()
        post_error_cov_daily_reg_t['A'].data = np.diag(grid['regarea'].data**(-1)).dot(post_error_cov_daily_reg_t['A'].data).dot(np.diag(grid['regarea'].data**(-1)))
        post_error_cov_daily_reg_list.append(post_error_cov_daily_reg_t)
    post_error_cov_daily_reg = xr.concat(post_error_cov_daily_reg_list, dim='time')
    save(post_error_cov_daily_reg, 'post_error_cov_daily_reg', config)
    post_error_cov_monthly_reg = post_error_cov_monthly.copy()
    post_error_cov_monthly_reg['A'].data = np.diag(grid['gridarea'].data).dot(post_error_cov_monthly_reg['A'].data).dot(np.diag(grid['gridarea'].data))
    post_error_cov_monthly_reg = post_error_cov_monthly_reg.assign_coords(reg_1=(['grid_1'], reg_coords(grid)))
    post_error_cov_monthly_reg = post_error_cov_monthly_reg.assign_coords(reg_2=(['grid_2'], reg_coords(grid)))
    post_error_cov_monthly_reg = post_error_cov_monthly_reg.groupby('reg_1').sum().groupby('reg_2').sum()
    post_error_cov_monthly_reg['A'].data = np.diag(grid['regarea'].data**(-1)).dot(post_error_cov_monthly_reg['A'].data).dot(np.diag(grid['regarea'].data**(-1)))
    save(post_error_cov_monthly_reg, 'post_error_cov_monthly_reg', config)
    
def flux_sd_to_reg(config, grid):
    """
    Output flux standard devation aggregated to regions
    """
    # Prior flux standard deviation
    prior_error_cov_daily_reg = xr.open_dataset(config['output_dir'] + 
                                                f"{config['name']}/prior_error_cov_daily_reg.nc")
    prior_error_cov_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                                  f"{config['name']}/prior_error_cov_monthly_reg.nc")
    prior_error_sd_daily_reg = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'reg'], 
                     np.array([np.sqrt(np.diag(prior_error_cov_daily_reg.sel(time=time)['B'].data)) 
                               for time in prior_error_cov_daily_reg['time'].data]))),
        coords=dict(
            time = (['time'], prior_error_cov_daily_reg['time'].data),
            reg=(['reg'], grid['reg'].data)))
    save(prior_error_sd_daily_reg, 'prior_error_sd_daily_reg', config)
    prior_error_sd_monthly_reg = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['reg'], np.sqrt(np.diag(prior_error_cov_monthly_reg['B'].data)))),
        coords=dict(
            reg=(['reg'], grid['reg'].data)))
    save(prior_error_sd_monthly_reg, 'prior_error_sd_monthly_reg', config)
    # Posterior flux standard deviation
    post_error_cov_daily_reg = xr.open_dataset(config['output_dir'] + 
                                                f"{config['name']}/post_error_cov_daily_reg.nc")
    post_error_cov_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                                  f"{config['name']}/post_error_cov_monthly_reg.nc")
    post_error_sd_daily_reg = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'reg'], 
                     np.array([np.sqrt(np.diag(post_error_cov_daily_reg.sel(time=time)['A'].data)) 
                               for time in post_error_cov_daily_reg['time'].data]))),
        coords=dict(
            time = (['time'], post_error_cov_daily_reg['time'].data),
            reg=(['reg'], grid['reg'].data)))
    save(post_error_sd_daily_reg, 'post_error_sd_daily_reg', config)
    post_error_sd_monthly_reg = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['reg'], np.sqrt(np.diag(post_error_cov_monthly_reg['A'].data)))),
        coords=dict(
            reg=(['reg'], grid['reg'].data)))
    save(post_error_sd_monthly_reg, 'post_error_sd_monthly_reg', config)
    
def flux_to_nz(config, grid):
    """
    Output flux aggregated over New Zealand.

    Optimized for memory efficiency - processes data in chunks to avoid
    creating large intermediate arrays.
    """
    import warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='divide by zero')
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value')

    # Determine output directory - files may be in output_dir or output_dir/name/
    output_dir = config['output_dir']
    name = config.get('name', '')

    # Check if files are in a subdirectory
    test_path = os.path.join(output_dir, name, 'prior_flux.nc') if name else None
    if name and os.path.exists(test_path):
        data_dir = os.path.join(output_dir, name)
    else:
        data_dir = output_dir

    # Prior flux
    # For regional mode, use already-aggregated regional flux files
    use_regional = config.get('use_regional_aggregation', False)
    if use_regional:
        prior_flux_reg_path = os.path.join(data_dir, 'prior_flux_reg.nc')
        if os.path.exists(prior_flux_reg_path):
            prior_flux = xr.open_dataset(prior_flux_reg_path)
            print(f"  flux_to_nz: Using regional prior flux for NZ aggregation")
        else:
            prior_flux = xr.open_dataset(os.path.join(data_dir, 'prior_flux.nc'))
    else:
        prior_flux = xr.open_dataset(os.path.join(data_dir, 'prior_flux.nc'))

    # Memory-efficient aggregation: compute weighted sum without creating full array
    # Get gridarea values and compute weights
    regarea_sum = float(grid['regarea'].sum())

    # Handle different prior_flux formats
    if 'grid' in prior_flux.dims:
        # Regional or grid format: (time, grid)
        # Use DataArray wrapper for safe element-wise multiplication
        gridarea_vals = grid['gridarea'].values
        gridarea_da = xr.DataArray(gridarea_vals, dims=['grid'])
        prior_flux_nz = (prior_flux['NEE'] * gridarea_da).sum('grid') / regarea_sum

    elif 'lat' in prior_flux.dims and 'lon' in prior_flux.dims:
        # Lat/lon format: (time, lat, lon)
        # Need to map gridarea to the same lat/lon grid
        # First check if we need to use grid['gridarea'] with grid['grididx']
        if 'grididx' in grid and 'gridarea' in grid:
            # Create a 2D gridarea array matching the lat/lon dimensions
            gridarea_2d = xr.DataArray(
                np.full((grid.sizes['lat'], grid.sizes['lon']), np.nan),
                dims=['lat', 'lon'],
                coords={'lat': grid['lat'].values, 'lon': grid['lon'].values}
            )
            # Fill in gridarea values where grididx is valid
            for i in range(grid.sizes['grid']):
                # Find lat/lon indices for this grid cell
                matches = np.where(grid['grididx'].values == i)
                if len(matches[0]) > 0:
                    lat_idx, lon_idx = matches[0][0], matches[1][0]
                    if 0 <= lat_idx < grid.sizes['lat'] and 0 <= lon_idx < grid.sizes['lon']:
                        gridarea_2d.values[lat_idx, lon_idx] = grid['gridarea'].values[i]

            # Fill NaN values with 0 (ocean or no data)
            gridarea_2d = gridarea_2d.fillna(0)

            # Compute weighted sum using einsum for memory efficiency
            # Process one time step at a time to avoid large arrays
            flux_vals = prior_flux['NEE'].values  # (time, lat, lon)
            area_vals = gridarea_2d.values  # (lat, lon)

            # Reshape for efficient computation
            n_time = flux_vals.shape[0]
            flux_flat = flux_vals.reshape(n_time, -1)  # (time, lat*lon)
            area_flat = area_vals.reshape(-1)  # (lat*lon,)

            # Compute weighted sum for each time step
            flux_weighted = flux_flat * area_flat  # Broadcasting
            flux_sum = flux_weighted.sum(axis=1) / regarea_sum

            prior_flux_nz = xr.DataArray(
                flux_sum,
                dims=['time'],
                coords={'time': prior_flux['time'].values}
            )
        else:
            # Fallback: direct multiplication (may use more memory)
            prior_flux_area = prior_flux * grid['gridarea']
            prior_flux_nz = prior_flux_area.sum('grid') / grid['regarea'].sum()
    else:
        # Unknown format - try direct approach
        gridarea_vals = grid['gridarea'].values
        prior_flux_nz = prior_flux['NEE'].dot(gridarea_vals) / regarea_sum

    # Daily/monthly aggregation
    if 't' in prior_flux_nz.coords:
        prior_flux_daily_nz = prior_flux_nz.groupby('t').mean()
    else:
        prior_flux_daily_nz = prior_flux_nz  # Skip daily aggregation if no 't' coordinate
    prior_flux_monthly_nz = prior_flux_nz.mean('time')

    # Convert DataArrays to Datasets for save function
    save(prior_flux_nz.to_dataset(name='NEE'), 'prior_flux_nz', config)
    save(prior_flux_daily_nz.to_dataset(name='NEE'), 'prior_flux_daily_nz', config)
    save(prior_flux_monthly_nz.to_dataset(name='NEE'), 'prior_flux_monthly_nz', config)

    # Posterior flux
    # For regional mode, use already-aggregated regional flux files
    if use_regional:
        post_flux_reg_path = os.path.join(data_dir, 'post_flux_reg.nc')
        if os.path.exists(post_flux_reg_path):
            post_flux = xr.open_dataset(post_flux_reg_path)
            print(f"  flux_to_nz: Using regional post flux for NZ aggregation")
        else:
            # Check multiple possible locations for posterior flux
            post_flux_path = os.path.join(data_dir, 'post_flux.nc')
            if not os.path.exists(post_flux_path):
                post_flux_path = os.path.join(data_dir, 'post_flux_combined.nc')
            if not os.path.exists(post_flux_path):
                cycle_dir = os.path.join(data_dir, 'cycle_001')
                if os.path.exists(cycle_dir):
                    post_flux_path = os.path.join(cycle_dir, 'posterior_flux.nc')
            if os.path.exists(post_flux_path):
                post_flux = xr.open_dataset(post_flux_path)
            else:
                print(f'  Warning: posterior flux file not found ({post_flux_path}), skipping flux_to_nz')
                return
    else:
        # Check multiple possible locations for posterior flux
        post_flux_path = os.path.join(data_dir, 'post_flux.nc')
        if not os.path.exists(post_flux_path):
            post_flux_path = os.path.join(data_dir, 'post_flux_combined.nc')
        if not os.path.exists(post_flux_path):
            cycle_dir = os.path.join(data_dir, 'cycle_001')
            if os.path.exists(cycle_dir):
                post_flux_path = os.path.join(cycle_dir, 'posterior_flux.nc')

        if os.path.exists(post_flux_path):
            post_flux = xr.open_dataset(post_flux_path)
        else:
            print(f'  Warning: posterior flux file not found ({post_flux_path}), skipping flux_to_nz')
            return

    # Same memory-efficient approach for posterior
    if 'grid' in post_flux.dims:
        # Grid format: use DataArray wrapper for safe element-wise multiplication
        gridarea_da = xr.DataArray(grid['gridarea'].values, dims=['grid'])
        post_flux_nz = (post_flux['NEE'] * gridarea_da).sum('grid') / regarea_sum
    elif 'lat' in post_flux.dims and 'lon' in post_flux.dims:
        if 'grididx' in grid and 'gridarea' in grid:
            # Create 2D gridarea array
            gridarea_2d = xr.DataArray(
                np.full((grid.sizes['lat'], grid.sizes['lon']), np.nan),
                dims=['lat', 'lon'],
                coords={'lat': grid['lat'].values, 'lon': grid['lon'].values}
            )
            for i in range(grid.sizes['grid']):
                matches = np.where(grid['grididx'].values == i)
                if len(matches[0]) > 0:
                    lat_idx, lon_idx = matches[0][0], matches[1][0]
                    if 0 <= lat_idx < grid.sizes['lat'] and 0 <= lon_idx < grid.sizes['lon']:
                        gridarea_2d.values[lat_idx, lon_idx] = grid['gridarea'].values[i]
            gridarea_2d = gridarea_2d.fillna(0)

            flux_vals = post_flux['NEE'].values
            area_vals = gridarea_2d.values
            n_time = flux_vals.shape[0]
            flux_flat = flux_vals.reshape(n_time, -1)
            area_flat = area_vals.reshape(-1)
            flux_weighted = flux_flat * area_flat
            flux_sum = flux_weighted.sum(axis=1) / regarea_sum

            time_coords = post_flux.get('time', None)
            if time_coords is None or len(time_coords) == 0:
                time_coords = range(len(flux_sum))

            post_flux_nz = xr.DataArray(
                flux_sum,
                dims=['time'],
                coords={'time': time_coords}
            )
        else:
            post_flux_area = post_flux * grid['gridarea']
            post_flux_nz = post_flux_area.sum('grid') / grid['regarea'].sum()
    else:
        gridarea_vals = grid['gridarea'].values
        post_flux_nz = post_flux['NEE'].dot(gridarea_vals) / regarea_sum

    # Daily/monthly aggregation
    if 't' in post_flux_nz.coords:
        post_flux_daily_nz = post_flux_nz.groupby('t').mean()
    else:
        post_flux_daily_nz = post_flux_nz  # Skip daily aggregation if no 't' coordinate
    post_flux_monthly_nz = post_flux_nz.mean('time')
    save(post_flux_nz.to_dataset(name='NEE'), 'post_flux_nz', config)
    save(post_flux_daily_nz.to_dataset(name='NEE'), 'post_flux_daily_nz', config)
    save(post_flux_monthly_nz.to_dataset(name='NEE'), 'post_flux_monthly_nz', config)

    # True flux
    if config['biosynthType'] != 'None':
        true_flux = xr.open_dataset(os.path.join(data_dir, 'true_flux.nc'))

        if 'grid' in true_flux.dims:
            # Grid format: use DataArray wrapper for safe element-wise multiplication
            gridarea_da = xr.DataArray(grid['gridarea'].values, dims=['grid'])
            true_flux_nz = (true_flux['NEE'] * gridarea_da).sum('grid') / regarea_sum
        elif 'lat' in true_flux.dims and 'lon' in true_flux.dims:
            if 'grididx' in grid and 'gridarea' in grid:
                gridarea_2d = xr.DataArray(
                    np.full((grid.sizes['lat'], grid.sizes['lon']), np.nan),
                    dims=['lat', 'lon'],
                    coords={'lat': grid['lat'].values, 'lon': grid['lon'].values}
                )
                for i in range(grid.sizes['grid']):
                    matches = np.where(grid['grididx'].values == i)
                    if len(matches[0]) > 0:
                        lat_idx, lon_idx = matches[0][0], matches[1][0]
                        if 0 <= lat_idx < grid.sizes['lat'] and 0 <= lon_idx < grid.sizes['lon']:
                            gridarea_2d.values[lat_idx, lon_idx] = grid['gridarea'].values[i]
                gridarea_2d = gridarea_2d.fillna(0)

                flux_vals = true_flux['NEE'].values
                area_vals = gridarea_2d.values
                n_time = flux_vals.shape[0]
                flux_flat = flux_vals.reshape(n_time, -1)
                area_flat = area_vals.reshape(-1)
                flux_weighted = flux_flat * area_flat
                flux_sum = flux_weighted.sum(axis=1) / regarea_sum

                true_flux_nz = xr.DataArray(
                    flux_sum,
                    dims=['time'],
                    coords={'time': true_flux['time'].values}
                )
            else:
                true_flux_area = true_flux * grid['gridarea']
                true_flux_nz = true_flux_area.sum('grid') / grid['regarea'].sum()
        else:
            gridarea_vals = grid['gridarea'].values
            true_flux_nz = true_flux['NEE'].dot(gridarea_vals) / regarea_sum

        # Daily/monthly aggregation
        if 't' in true_flux_nz.coords:
            true_flux_daily_nz = true_flux_nz.groupby('t').mean()
        else:
            true_flux_daily_nz = true_flux_nz  # Skip daily aggregation if no 't' coordinate
        true_flux_monthly_nz = true_flux_nz.mean('time')
        save(true_flux_nz.to_dataset(name='NEE'), 'true_flux_nz', config)
        save(true_flux_daily_nz.to_dataset(name='NEE'), 'true_flux_daily_nz', config)
        save(true_flux_monthly_nz.to_dataset(name='NEE'), 'true_flux_monthly_nz', config)
               
def flux_cov_to_nz(config, grid):
    """
    Output flux uncertainty covariance aggregated over New Zealand
    """
    # Prior flux uncertainties
    prior_error_cov_daily = xr.open_dataset(config['output_dir'] + 
                                            f"{config['name']}/prior_error_cov_daily.nc")
    prior_error_cov_monthly = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/prior_error_cov_monthly.nc")
    prior_error_cov_daily_nz_list = []
    for time in range(0,len(prior_error_cov_daily['time'].data)):
        prior_error_cov_daily_nz_t = prior_error_cov_daily.isel(time=time)
        prior_error_cov_daily_nz_t['B'].data = np.diag(grid['gridarea'].data).dot(prior_error_cov_daily_nz_t['B'].data).dot(np.diag(grid['gridarea'].data))
        prior_error_cov_daily_nz_t = prior_error_cov_daily_nz_t.sum() / np.sum(grid['regarea'].data**2)
        prior_error_cov_daily_nz_list.append(prior_error_cov_daily_nz_t)
    prior_error_cov_daily_nz = xr.concat(prior_error_cov_daily_nz_list, dim='time')
    save(prior_error_cov_daily_nz, 'prior_error_cov_daily_nz', config)
    prior_error_cov_monthly_nz = prior_error_cov_monthly.copy()
    prior_error_cov_monthly_nz['B'].data = np.diag(grid['gridarea'].data).dot(prior_error_cov_monthly_nz['B'].data).dot(np.diag(grid['gridarea'].data))
    prior_error_cov_monthly_nz = prior_error_cov_monthly_nz.sum() / (np.sum(grid['regarea'].data)**2)
    save(prior_error_cov_monthly_nz, 'prior_error_cov_monthly_nz', config)
    # Posterior flux uncertainties
    post_error_cov_daily = xr.open_dataset(config['output_dir'] + 
                                            f"{config['name']}/post_error_cov_daily.nc")
    post_error_cov_monthly = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/post_error_cov_monthly.nc")
    post_error_cov_daily_nz_list = []
    for time in range(0,len(post_error_cov_daily['time'].data)):
        post_error_cov_daily_nz_t = post_error_cov_daily.isel(time=time)
        post_error_cov_daily_nz_t['A'].data = np.diag(grid['gridarea'].data).dot(post_error_cov_daily_nz_t['A'].data).dot(np.diag(grid['gridarea'].data))
        post_error_cov_daily_nz_t = post_error_cov_daily_nz_t.sum() / np.sum(grid['regarea'].data**2)
        post_error_cov_daily_nz_list.append(post_error_cov_daily_nz_t)
    post_error_cov_daily_nz = xr.concat(post_error_cov_daily_nz_list, dim='time')
    save(post_error_cov_daily_nz, 'post_error_cov_daily_nz', config)
    post_error_cov_monthly_nz = post_error_cov_monthly.copy()
    post_error_cov_monthly_nz['A'].data = np.diag(grid['gridarea'].data).dot(post_error_cov_monthly_nz['A'].data).dot(np.diag(grid['gridarea'].data))
    post_error_cov_monthly_nz = post_error_cov_monthly_nz.sum() / (np.sum(grid['regarea'].data)**2)
    save(post_error_cov_monthly_nz, 'post_error_cov_monthly_nz', config)
    
def flux_sd_to_nz(config, grid):
    """
    Output flux standard devation aggregated over New Zealand
    """
    # Prior flux standard deviation
    prior_error_cov_daily_nz = xr.open_dataset(config['output_dir'] + 
                                                f"{config['name']}/prior_error_cov_daily_nz.nc")
    prior_error_cov_monthly_nz= xr.open_dataset(config['output_dir'] + 
                                                  f"{config['name']}/prior_error_cov_monthly_nz.nc")
    prior_error_sd_daily_nz = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'nz'], 
                     np.array([[np.sqrt(prior_error_cov_daily_nz.sel(time=time)['B'].data)]
                               for time in prior_error_cov_daily_nz['time'].data]))),
        coords=dict(
            time = (['time'], prior_error_cov_daily_nz['time'].data),
            nz=(['nz'], ['nz'])))
    save(prior_error_sd_daily_nz, 'prior_error_sd_daily_nz', config)
    prior_error_sd_monthly_nz = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['nz'], [np.sqrt(prior_error_cov_monthly_nz['B'].data)])),
        coords=dict(
            nz=(['nz'], ['nz'])))
    save(prior_error_sd_monthly_nz, 'prior_error_sd_monthly_nz', config)
    # Posterior flux standard deviation
    post_error_cov_daily_nz = xr.open_dataset(config['output_dir'] + 
                                                f"{config['name']}/post_error_cov_daily_nz.nc")
    post_error_cov_monthly_nz= xr.open_dataset(config['output_dir'] + 
                                                  f"{config['name']}/post_error_cov_monthly_nz.nc")
    post_error_sd_daily_nz = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['time', 'nz'], 
                     np.array([[np.sqrt(post_error_cov_daily_nz.sel(time=time)['A'].data)]
                               for time in post_error_cov_daily_nz['time'].data]))),
        coords=dict(
            time = (['time'], post_error_cov_daily_nz['time'].data),
            nz=(['nz'], ['nz'])))
    save(post_error_sd_daily_nz, 'post_error_sd_daily_nz', config)
    post_error_sd_monthly_nz = xr.Dataset(
        data_vars=dict(
            NEE_unc=(['nz'], [np.sqrt(post_error_cov_monthly_nz['A'].data)])),
        coords=dict(
            nz=(['nz'], ['nz'])))
    save(post_error_sd_monthly_nz, 'post_error_sd_monthly_nz', config)

def post_process(year, month, config):
    """
    Post-process inversion output.
    """
    print('...Post-processing inversion output...')
    # Load grid
    # For regional aggregation mode, use the configured grid_file (e.g., grid3)
    use_regional = config.get('use_regional_aggregation', False)
    if use_regional:
        grid_file = config.get('grid_file', 'grid3_new_regions_smooth.nc')
        grid = xr.open_dataset(config['input_dir'] + f"grid/{grid_file}")
        print(f"  Using grid file for regional mode: {grid_file}")
    else:
        grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")

    # Check if cycling mode is enabled
    use_cycling = config.get('use_cycling', False)

    # Check if regional mode is enabled
    use_regional = config.get('use_regional_aggregation', False)

    if use_cycling:
        # Cycling mode: skip steps that require error covariance files
        flux_to_lat_lon(config, grid)
        if _save_observation_products(config, grid):
            print('  Saved true/prior/post simulated observations')
        else:
            print('  Skipping simulated observation products (Jacobian or observation inputs unavailable)')
        data_dir = _resolve_run_data_dir(config)
        if _covariance_outputs_exist(data_dir) and not _sd_outputs_exist(data_dir):
            calc_flux_sd(config)
        if _sd_outputs_exist(data_dir):
            flux_sd_to_lat_lon(config, grid)
            print('  Saved prior/post flux SD lat-lon products')
        else:
            print('  Skipping flux SD lat-lon products (covariance/SD inputs unavailable)')
        # Output flux aggregated to regions
        flux_to_reg(config, grid)
        # Output flux aggregated over New Zealand
        # Skip for regional mode - flux_to_nz expects grid-matched dimensions
        if not use_regional:
            flux_to_nz(config, grid)
        print('...Cycling post-processing complete (limited output)...')
    else:
        # Standard mode: run all post-processing steps
        # For regional mode, skip lat/lon conversion and covariance processing
        if not use_regional:
            # Output flux on latitude-longitude grid
            flux_to_lat_lon(config, grid)
            # Calculate flux standard deviation
            calc_flux_sd(config)
            # Output flux standard deviation output on latitude-longitude grid
            flux_sd_to_lat_lon(config, grid)
            # Output flux aggregated to regions
            flux_to_reg(config, grid)
            # Output flux uncertainty covariance aggregated to regions
            flux_cov_to_reg(config, grid)
            # Output flux standard devation aggregated to regions
            flux_sd_to_reg(config, grid)
            # Output flux aggregated over New Zealand
            flux_to_nz(config, grid)
            # Output flux uncertainty covariance aggregated over New Zealand
            flux_cov_to_nz(config, grid)
            # Output flux standard devation aggregated over New Zealand
            flux_sd_to_nz(config, grid)
        else:
            # Regional mode: only do flux aggregation (covariance not available)
            flux_to_reg(config, grid)
            flux_to_nz(config, grid)
            print('...Regional post-processing complete (limited output - covariance not calculated)...')
# -----------------------------------------------------------------------------
