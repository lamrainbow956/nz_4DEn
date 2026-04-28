#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct Jacobian matrix.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import os
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta
# Import custom modules
from util_funcs import debug,save, grid_sum, groupby_sum_multicoords, get_nc_files, stilt2dilution,grid_weight_mean, get_valid_grid_indices
from data.obs_preprocessor import ObsPreprocessor
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def validate_raw_observation_operator_config(config):
    """
    Validate the experimental raw-observation path requirements.
    """
    if not config.get('use_raw_observation_operator', False):
        return
    if not config.get('use_regional_aggregation', False):
        raise ValueError("Raw observation operator requires regional aggregation to define S")
    if config.get('n_regions') is None:
        raise ValueError("Raw observation operator requires config['n_regions']")


def resolve_jacobian_path(config):
    """
    Resolve the configured Jacobian path.

    FourDEnVar should not silently fall back to a default Jacobian file because
    a mismatched lag dimension or grid layout changes the assimilation state.
    """
    jacobian_file = config.get('jacobian_file')
    if not jacobian_file:
        raise ValueError("FourDEnVar requires config['jacobian_file']")

    input_dir = config.get('input_dir', 'input_dir')
    return os.path.join(input_dir, 'jacobian', jacobian_file)


def validate_jacobian_semantics(jac, config, expected_obs_steps):
    """
    Validate the Jacobian dimensions against the active cycling configuration.
    """
    validate_raw_observation_operator_config(config)
    if 'obs_time' not in jac.sizes:
        raise ValueError("Jacobian missing obs_time dimension")
    if jac.sizes['obs_time'] != expected_obs_steps:
        raise ValueError("Jacobian obs_time does not match expected observation steps")
    if 'station' not in jac.sizes or jac.sizes['station'] != len(config['stations']):
        raise ValueError("Jacobian station dimension does not match config stations")
    if 'time' not in jac.sizes or jac.sizes['time'] != config['window_length']:
        raise ValueError("Jacobian time dimension does not match window_length")
    if 'grid' not in jac.sizes:
        raise ValueError("Jacobian missing grid dimension")
    if config.get('use_regional_aggregation', False):
        n_regions = config['n_regions']
        if jac.sizes['grid'] < n_regions:
            raise ValueError("Jacobian grid dimension is incompatible with regional state")


def create_empty_dataset(config, grid):
    """
    Create empty DataArray
    """
    unique_indices = get_valid_grid_indices(grid)
    
    zero=xr.Dataset(
        data_vars=dict(
            H=(['grid', 'time'], 
                np.zeros((
                    int(len(unique_indices)), 
                    len(config['times']))))),
        coords=dict(
            grid=(['grid'], np.arange(len(unique_indices))),
            time=(['time'], config['times'])))
    zero = zero.resample(time=config['sub_daily_agg'], origin=0).sum(dim='time')
    if config['temp_agg'] == 'day':
        zero = zero.assign_coords({'year' : ('time', zero['time.year'].data)})
        zero = zero.assign_coords({'t' : ('time', zero['time.dayofyear'].data)})
        zero = zero.assign_coords({'hour' : ('time', zero['time.hour'].data)})
    else:
        zero = groupby_sum_multicoords(da=zero, 
                                       fields=['time.year',
                                               'time.{}'.format(config['temp_agg']), 
                                               'time.hour'])
    return zero

def calc_jacobian_element(obs_time, config, grid):
    """
    Calculate Jacobian element
    """
    ### convert stilt fp to dilution format### cara revision
    
    time_str = obs_time.strftime('%Y%m%dT%H')
    time_str_stilt = obs_time.strftime('%Y%m%d%H') + "00"
    stilt_fp_files = get_nc_files((f"{config['input_dir']}"+ f"name/stilt_fp/"),time_str_stilt)
    
    ####print(f"stilt_timestamp:{time_str_stilt}" + f"dilution_timestamp:{time_str}")
    
    # Covert Stilt footprint to dilution format
    dilution_file_path = os.path.join(config['input_dir'], f"name/footprints/dilution_{time_str}.nc")
    if not os.path.exists(dilution_file_path):
        dilution = stilt2dilution(stilt_fp_files,obs_time,time_str,config,grid)
        debug(f"File {dilution_file_path} does not exist, executing stilt2dilution...")
    
    print("The code is just applied for NEE case, And if the backtrack time is over 5 days. Please rewrite the code")

    adjusted_start_time = config['times'][0] - timedelta(days=5)

    # Use explicit path if prior_flux_path is available, otherwise use glob pattern
    prior_flux_path = config.get('prior_flux')
    if prior_flux_path and os.path.exists(prior_flux_path):
        flux = xr.open_dataset(prior_flux_path).sel(time=slice(adjusted_start_time, config['times'][-1])).load()
    else:
        flux = xr.open_mfdataset(config['input_dir'] +
                               f"priors/priors/land/{config['biopriorType']}/" +
                              "prior_*.nc").sel(time=slice(adjusted_start_time,config['times'][-1])).load()
    # Create empty Dataset
    zero = create_empty_dataset(config, grid)
    # Load dilution data
    dilution = xr.open_dataset(dilution_file_path)['foot'].fillna(0)
    # Aggregate in space
    dilution = dilution.transpose('lat', 'lon', 'time', 'station', 'obs_time')
    a = dilution.data.reshape(-1, 
                                          len(dilution['time']), 
                                          len(dilution['station']), 
                                          len(dilution['obs_time']))
    # Extract num_grids from grid dataset
    unique_grid_indices = get_valid_grid_indices(grid)
    num_grids = len(unique_grid_indices)
    # Initialize an array to store the results with shape (num_grids, 24, 2, 1)
    dilution_data_weighted = np.zeros((num_grids, a.shape[1], a.shape[2], a.shape[3]))
    
    for t in range(a.shape[1]):  # 时间步长，从 0 到 23
        flux['time'] = pd.to_datetime(flux['time'])
        flux_slice = flux.sel(time=dilution.time[t])
        flux_da = flux_slice['NEE']
        flat_flux = flux_da.values.flatten()

        for s in range(a.shape[2]):  # 站点，从 0 到 1
            for o in range(a.shape[3]):  # 观测时间，从 0 到 0（因为只有1个观测时间）
                dilution_data_flat = a[:, t, s, o].flatten()
                weighted_avg = grid_weight_mean(dilution_data_flat, flat_flux, grid)
                dilution_data_weighted[:, t, s, o] = weighted_avg.reshape(num_grids)
    #dilution_data = np.nan_to_num(np.apply_along_axis(grid_sum, 0, dilution_data, grid=grid))
    dilution = xr.Dataset(
        data_vars=dict(dilution=(['grid', 'time', 'station', 'obs_time'], 
                                 dilution_data_weighted)),
        coords=dict(
            grid=(['grid'], np.arange(len(unique_grid_indices))),
            time=(['time'], dilution['time'].data),
            station=(['station'], np.array(config['stations'])),
            obs_time=(['obs_time'], dilution['obs_time'].data)))
    # Aggregate in time
    dilution = dilution.sortby('time').resample(time=config['sub_daily_agg'], origin=0).sum(dim='time')
    if config['temp_agg'] == 'day':
        dilution = dilution.assign_coords(year=('time', dilution['time.year'].data),
                                          t=('time', dilution['time.dayofyear'].data),
                                          hour=('time', dilution['time.hour'].data))
    else:
        dilution = groupby_sum_multicoords(da=dilution, fields=['time.year', 
                                                                f"time.{config['temp_agg']}", 
                                                                'time.hour'])
    dilution, z = xr.align(dilution, zero, join='right', fill_value=0)
    dilution = dilution.assign_coords(time=('time', range(1, len(dilution['time']) + 1)))
    dilution = dilution.transpose('obs_time', 'grid', 'time', 'station').fillna(0)
    return dilution


def build_hourly_native_response_for_cycle(dilution):
    """
    Preserve hourly native response before temporal aggregation.

    This helper provides the narrow call boundary needed by the late temporal
    aggregation path: cycling can consume hourly native response directly,
    without changing the existing pre-aggregated Jacobian construction path.
    """
    if isinstance(dilution, xr.Dataset):
        if 'dilution' in dilution.data_vars:
            response = dilution['dilution']
        else:
            response = list(dilution.data_vars.values())[0]
    else:
        response = dilution

    response = response.fillna(0)
    return response.transpose('obs_time', 'station', 'time', 'grid')


def validate_jacobian_dimensions(config, expected_n_regions=None, expected_n_time_steps=None):
    """
    Validate Jacobian file dimensions against configuration requirements.

    Args:
        config: Configuration dictionary
        expected_n_regions: Expected number of regions/grid cells
        expected_n_time_steps: Expected number of time steps (obs_time dimension)

    Returns:
        is_valid: True if Jacobian exists and matches requirements, False otherwise
        reason: String explaining why validation failed (if is_valid is False)
    """
    try:
        jac_path = resolve_jacobian_path(config)
    except ValueError as exc:
        return False, str(exc)

    # Check if file exists
    if not os.path.exists(jac_path):
        return False, f"Jacobian file not found: {jac_path}"

    try:
        jac = xr.open_dataset(jac_path)

        if expected_n_time_steps is not None:
            semantic_config = dict(config)
            if expected_n_regions is not None and semantic_config.get('n_regions') is None:
                semantic_config['n_regions'] = expected_n_regions
            validate_jacobian_semantics(jac, semantic_config, expected_n_time_steps)

        return True, "Jacobian dimensions OK"

    except Exception as e:
        return False, f"Error reading Jacobian: {str(e)}"


def generate_jacobian_if_needed(config, year, month):
    """
    Generate Jacobian file if it doesn't exist or doesn't match requirements.

    This is a convenience wrapper around construct_jacobian for use in cycling 4DEnVar.

    Args:
        config: Configuration dictionary
        year: Year for Jacobian generation
        month: Month for Jacobian generation
    """
    # Just call construct_jacobian which handles validation internally
    construct_jacobian(year, month, config)


def construct_jacobian(year, month, config):
    """
    Construct Jacobian matrix.

    First validates that existing Jacobian matches requirements.
    If validation fails, raises error with instructions.

    Args:
        year: Year for Jacobian
        month: Month for Jacobian
        config: Configuration dictionary
    """
    print('...constructing jacobian...')

    # Calculate expected dimensions
    use_regional = config.get('use_regional_aggregation', False)
    expected_n_regions = config.get('n_regions', None) if use_regional else None

    obs_hours = config.get('obs_hours', [0, 3, 6, 9, 12, 15, 18, 21])
    from calendar import monthrange
    days_in_month = monthrange(year, month)[1]
    expected_n_time_steps = days_in_month * len(obs_hours)

    # Validate existing Jacobian
    is_valid, reason = validate_jacobian_dimensions(
        config,
        expected_n_regions=expected_n_regions,
        expected_n_time_steps=expected_n_time_steps
    )

    if is_valid:
        print(f"  Jacobian validation passed: {reason}")
        return

    # Jacobian validation failed - provide helpful error message
    print(f"  Jacobian validation failed: {reason}")

    # Get current Jacobian file info
    try:
        jac_path = resolve_jacobian_path(config)
    except ValueError:
        jac_path = None

    if jac_path and os.path.exists(jac_path):
        jac = xr.open_dataset(jac_path)
        current_n_grid = jac.sizes.get('grid', 'N/A')
        current_n_time = jac.sizes.get('time', jac.sizes.get('obs_time', 'N/A'))
        print(f"  Current Jacobian: grid={current_n_grid}, time={current_n_time}")
        print(f"  Expected:         grid={expected_n_regions}, time={expected_n_time_steps}")

    print("")
    print("  ACTION REQUIRED: Generate Jacobian with correct dimensions.")
    print(f"  Run: python scripts/generate_grid3_jacobian.py --config {config.get('name', 'config.yml')}")
    print("  Or update config to point to an existing Jacobian file with correct dimensions.")
    print("")

    raise RuntimeError(
        f"Jacobian dimension mismatch. Expected grid={expected_n_regions}, time={expected_n_time_steps}. "
        f"Please generate Jacobian first."
    )
# -----------------------------------------------------------------------------
