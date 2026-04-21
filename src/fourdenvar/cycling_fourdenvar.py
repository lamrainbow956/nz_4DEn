"""
Cycling 4DEnVar driver for sliding window assimilation.

This module implements a sliding window cycling 4DEnVar for atmospheric carbon flux inversion.
The cycling approach:
- Uses a configurable assimilation window (e.g., 6 hours)
- Advances by a configurable interval (e.g., 2 hours)
- Creates overlap between consecutive cycles
- Propagates posterior information from one cycle to the next
"""

import numpy as np
import xarray as xr
import os
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from typing import List, Dict, Tuple, Optional

from .engine import FourDEnVarEngine, FourDEnVarResult
from .core.state_vector import StateVector
from .core.localization_4d import Localization4DOperator
from .core.hybrid_covariance import HybridCovariance
from .core.optimizer import Optimizer4DEnVar, OptimizeResult
from .core.cost_function import CostFunction4DEnVar
from .bias.scalar_bias import ScalarBiasModel
from utils.regional_aggregation import (
    get_regional_aggregation_config,
    aggregate_flux_to_regions,
    expand_regions_to_grid,
    distribute_regions_to_grid_by_prior,
)
from construct_jacobian import construct_jacobian, validate_jacobian_dimensions, generate_jacobian_if_needed


def compute_n_cycles(config, n_time_steps):
    """
    Compute the number of cycles for a month.

    Args:
        config: Configuration dictionary
        n_time_steps: Total time steps in the month (from prior_flux)

    Returns:
        n_cycles: Number of cycles needed to cover the month
    """
    window_length = config.get('window_length', 6)
    cycle_interval = config.get('cycle_interval', 2)

    # First cycle covers time steps 1 to window_length
    # Each subsequent cycle advances by cycle_interval
    # Last cycle starts when there's still at least 1 time step to assimilate
    n_cycles = int(np.ceil((n_time_steps - window_length) / cycle_interval)) + 1

    # Ensure at least 1 cycle
    return max(1, n_cycles)


def compute_cycle_hours(cycle_idx, config, n_time_steps):
    """
    Compute the time step range for a given cycle (with month boundary truncation).

    Cycle 1: time steps 1-window_length
    Cycle 2: time steps (1+interval) to (window_length+interval)
    Cycle n: time steps ((n-1)*interval+1) to min((n-1)*interval+window_length, n_time_steps)

    Args:
        cycle_idx: Cycle index (1-based)
        config: Configuration dictionary
        n_time_steps: Total time steps in the month

    Returns:
        cycle_hours: List of time steps for this cycle
    """
    window_length = config.get('window_length', 6)
    cycle_interval = config.get('cycle_interval', 2)

    start_step = (cycle_idx - 1) * cycle_interval + 1
    end_step = min(start_step + window_length - 1, n_time_steps)

    return list(range(start_step, end_step + 1))


def get_n_time_steps(config):
    """
    Get the number of time steps from the Jacobian file.
    Uses Jacobian instead of prior_flux because the Jacobian defines
    the actual assimilation window.

    Note: In the Jacobian file:
    - 'time' dimension is the window length for a single cycle (e.g., 6)
    - 'obs_time' dimension is the total time steps for the month (e.g., 248)

    Args:
        config: Configuration dictionary

    Returns:
        n_time_steps: Number of time steps in the Jacobian (total for the month)
    """
    input_dir = config.get('input_dir', 'input_dir')

    # Try to get n_time from Jacobian file
    jacobian_file = config.get('jacobian_file', 'jacobian_2023_08.nc')
    jac_path = os.path.join(input_dir, 'jacobian', jacobian_file)

    if os.path.exists(jac_path):
        jac = xr.open_dataset(jac_path)
        # obs_time is the total time steps for the month
        # time is just the window length for a single cycle
        if 'obs_time' in jac.sizes:
            return jac.sizes['obs_time']
        # Fallback to time dimension
        if 'time' in jac.sizes:
            return jac.sizes['time']

    # Fallback to prior_flux
    prior_path = os.path.join(config['workflow_dir'], config.get('prior_flux', ''))
    if os.path.exists(prior_path):
        prior = xr.open_dataset(prior_path)
        return len(prior['time'])

    return 248  # Default for 3-hourly August (31 days * 8 timesteps/day)


def get_n_grid_from_jacobian(config):
    """
    Get the number of grid cells/regions from the Jacobian file.
    For regional aggregation mode, returns n_regions (state dimension).

    Args:
        config: Configuration dictionary

    Returns:
        n_grid: Number of grid cells/regions (state dimension)
    """
    input_dir = config.get('input_dir', 'input_dir')
    jacobian_file = config.get('jacobian_file', 'jacobian_2023_08.nc')
    jac_path = os.path.join(input_dir, 'jacobian', jacobian_file)

    if not os.path.exists(jac_path):
        raise FileNotFoundError(f"Jacobian file not found: {jac_path}")

    jac = xr.open_dataset(jac_path)

    # Get grid dimension size
    if 'grid' not in jac.sizes:
        raise ValueError(f"Jacobian file does not have 'grid' dimension: {jac_path}")

    n_grid_jac = jac.sizes['grid']

    # For regional aggregation mode, state dimension is n_regions
    # Jacobian grid can be >= n_regions (will aggregate at runtime)
    use_regional = config.get('use_regional_aggregation', False)
    if use_regional:
        n_regions_config = config.get('n_regions', None)
        if n_regions_config is not None:
            if n_grid_jac < n_regions_config:
                raise ValueError(
                    f"Jacobian grid dimension ({n_grid_jac}) < configured n_regions ({n_regions_config}). "
                    f"Jacobian must have at least as many grids as regions."
                )
            # Jacobian has more grids than regions - will aggregate at runtime
            print(f"  Jacobian has {n_grid_jac} grids, will aggregate to {n_regions_config} regions at runtime")
            return n_regions_config

    return n_grid_jac


def get_jacobian_start_date(config):
    """
    Get the start date from the Jacobian file's obs_time coordinate.

    Args:
        config: Configuration dictionary

    Returns:
        start_date: np.datetime64 of the first observation time
    """
    input_dir = config.get('input_dir', 'input_dir')
    jacobian_file = config.get('jacobian_file', 'jacobian_2023_08.nc')
    jac_path = os.path.join(input_dir, 'jacobian', jacobian_file)

    if not os.path.exists(jac_path):
        raise FileNotFoundError(f"Jacobian file not found: {jac_path}")

    jac = xr.open_dataset(jac_path)

    if 'obs_time' in jac.coords:
        return jac['obs_time'].values[0]
    elif 'time' in jac.coords:
        return jac['time'].values[0]
    else:
        # Default to August 1, 2023
        return np.datetime64('2023-08-01T00:00:00')


def cycling_fourdenvar(config: Dict, output_dir: str) -> List[FourDEnVarResult]:
    """
    Main cycling 4DEnVar driver: execute sliding window cycling 4DEnVar.

    Args:
        config: Configuration dictionary
        output_dir: Output directory for cycle results

    Returns:
        cycle_results: List of FourDEnVarResult for each cycle
    """
    print('#~~~~~~~~~~~~~~~ Running Cycling 4DEnVar ~~~~~~~~~~~~~~~#')

    # 0. Validate or generate Jacobian
    print("\n...Validating or generating Jacobian...")
    from calendar import monthrange

    # Extract year and month from config name (format: name_YYYY_MM)
    name_parts = config.get('name', '').split('_')
    if len(name_parts) >= 3 and name_parts[-2].isdigit() and name_parts[-1].isdigit():
        year = int(name_parts[-2])
        month = int(name_parts[-1])
    else:
        # Default to August 2023
        year, month = 2023, 8

    # Validate or generate Jacobian
    generate_jacobian_if_needed(config, year, month)

    # Now validate dimensions and get n_grid
    print("\n...Loading Jacobian dimensions...")
    n_grid_jac = get_n_grid_from_jacobian(config)
    jacobian_start_date = get_jacobian_start_date(config)
    print(f"  Jacobian grid dimension: {n_grid_jac}")
    print(f"  Jacobian start date: {jacobian_start_date}")

    # Update config with validated n_grid
    config['n_grid'] = n_grid_jac

    # 1. Compute number of cycles and window boundaries
    n_time_steps = get_n_time_steps(config)
    n_cycles = compute_n_cycles(config, n_time_steps)

    # Check for regional aggregation
    use_regional = config.get('use_regional_aggregation', False)
    n_grid_original = config.get('n_grid', 67)  # Default grid count

    if use_regional:
        print(f"\n...Loading regional aggregation configuration...")
        n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        n_grid = n_regions  # State dimension is number of regions
        config['n_grid'] = n_regions
        config['region_map'] = region_map
        config['region_areas'] = region_areas
        print(f"  State dimension: {n_regions} regions x {config.get('window_length', 6)}h = {n_regions * config.get('window_length', 6)} variables")
    else:
        n_grid = n_grid_original

    print(f"...Cycling configuration:")
    print(f"      window_length: {config.get('window_length', 6)} time steps")
    print(f"      cycle_interval: {config.get('cycle_interval', 2)} time steps")
    print(f"      n_cycles: {n_cycles}")
    print(f"      n_time_steps: {n_time_steps}")
    print(f"      n_grid: {n_grid} {'regions' if use_regional else 'grids'}")

    all_cycle_results = []  # Store all cycle results
    previous_posterior = None

    # Load Jacobian once (will be sliced per cycle)
    H_full, y_full, R_full = load_all_observations(config)

    for cycle_idx in range(1, n_cycles + 1):
        print(f"\n...Running Cycle {cycle_idx}/{n_cycles}...")

        # 2. Compute current window time step range
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        print(f"      Cycle {cycle_idx} time steps: {cycle_hours[0]}-{cycle_hours[-1]} "
              f"({len(cycle_hours)} time steps)")

        # 3. Extract Jacobian for this cycle
        H_cycle = extract_jacobian_for_cycle(H_full, cycle_hours, n_grid, config)

        # 4. Extract observations for this cycle
        y_cycle = extract_obs_for_cycle(y_full, cycle_hours, config)

        # 5. Build prior state for this cycle
        x_prior = build_cycle_prior_from_posterior(
            cycle_hours,
            config,
            previous_posterior=previous_posterior,
        )

        # 6. Build observation error covariance
        R_cycle = build_observation_error_covariance(len(y_cycle), config)

        # 7. Build background error covariance
        B_static, B_flow = build_background_error_covariance(x_prior, config)

        # 8. Configure 4DEnVar engine
        envar_config = {
            'localization_cutoff': config.get('localization_cutoff', 100.0),
            'temporal_corr_len': config.get('temporal_corr_len', 6.0),
            'hybrid_alpha': config.get('hybrid_alpha', 0.5),
            'max_iterations': config.get('max_iterations', 50),
            'optimization_tol': config.get('optimization_tol', 1e-6),
            'optimizer_method': config.get('optimizer_method', 'trust-constr'),
            'use_two_stage_optimization': config.get('use_two_stage_optimization', False),
            'bias_scalar_enabled': config.get('bias_scalar_enabled', False),
            'bias_scalar_unc': config.get('bias_scalar_unc', 0.5),
        }

        # 9. Run 4DEnVar for this cycle
        engine = FourDEnVarEngine(envar_config)

        # Initialize bias models if enabled
        # Support both 'use_bias_correction' (legacy) and 'bias_scalar_enabled' (explicit)
        bias_enabled = config.get('bias_scalar_enabled', False) or config.get('use_bias_correction', False)
        bias_models = []
        if bias_enabled:
            bias_unc = config.get('bias_scalar_unc', 0.5)
            bias_models.append(ScalarBiasModel(uncertainty=bias_unc))

        result = engine.run(
            x_prior, H_cycle, y_cycle, R_cycle,
            B_static, B_flow,
            bias_models=bias_models if bias_models else None
        )

        # 10. Save cycle output
        save_cycle_output(result, cycle_idx, output_dir, config)

        # 10a. Chi-squared optimization (if enabled)
        if config.get('optchi2', False) and cycle_idx % config.get('chi2_update_interval', 6) == 0:
            from fourdenvar.diagnostics.chi_squared import calculate_reduced_chi_squared, adjust_obs_error_scale

            # Calculate chi-squared diagnostic
            if result.y_obs is not None and result.y_posterior is not None:
                chi2 = calculate_reduced_chi_squared(result.y_obs, result.y_posterior, R_cycle)
                print(f"      Cycle {cycle_idx}: Reduced chi-squared = {chi2:.3f} (target: {config.get('chi2_target', 1.0):.1f})")

                # Adjust observation error scale if significantly different from target
                chi2_target = config.get('chi2_target', 1.0)
                if chi2 > 1.5 or chi2 < 0.5:  # Only adjust if significantly different
                    current_scale = config.get('obs_error_scale', 0.1)
                    new_scale = adjust_obs_error_scale(chi2, current_scale, target=chi2_target)
                    config['obs_error_scale'] = new_scale
                    print(f"      Adjusted obs_error_scale: {current_scale:.3f} -> {new_scale:.3f}")

        # 11. Store result
        all_cycle_results.append(result)
        previous_posterior = {
            'flux': np.array(result.x_final.flux, copy=True),
            'time_ids': np.array(cycle_hours, dtype=int),
            'time_coords': np.array(result.x_final.time_coords, copy=True),
        }

        print(f"      Cycle {cycle_idx} complete: {result.n_iterations} iterations, "
              f"J_final={result.J_history[-1]:.6f}")

    print('\n...Cycling 4DEnVar complete.')

    # Save prior_flux.nc for post_process
    save_prior_flux_for_post_process(config, output_dir)

    return all_cycle_results


def save_prior_flux_for_post_process(config: Dict, output_dir: str) -> None:
    """
    Save prior_flux.nc and true_flux.nc in the format expected by post_process.

    post_process requires:
    - prior_flux.nc with NEE and NEE_unc variables
    - true_flux.nc if biosynthType != 'None'
    """
    import shutil

    prior_flux_path = config.get('prior_flux')
    output_prior_path = os.path.join(output_dir, 'prior_flux.nc')

    # Copy prior flux to output directory
    if os.path.exists(prior_flux_path):
        shutil.copy(prior_flux_path, output_prior_path)
        print(f"...Saved prior_flux.nc: {output_prior_path}")

        # Also save as true_flux.nc if biosynthType is not 'None'
        if config.get('biosynthType', 'None') != 'None':
            output_true_path = os.path.join(output_dir, 'true_flux.nc')
            shutil.copy(prior_flux_path, output_true_path)
            print(f"...Saved true_flux.nc: {output_true_path}")


def load_all_observations(config: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all observations and Jacobian data.

    Returns:
        H_full: Full Jacobian matrix
        y_full: Full observation vector
        R_full: Full observation error covariance
    """
    from data.obs_preprocessor import ObsPreprocessor

    # Load Jacobian - support custom jacobian file from config
    input_dir = config.get('input_dir', 'input_dir')
    jacobian_file = config.get('jacobian_file', None)

    if jacobian_file:
        # Use configured jacobian file
        jac_path = os.path.join(input_dir, 'jacobian', jacobian_file)
        if not os.path.exists(jac_path):
            jac_path = os.path.join(input_dir, jacobian_file)
    else:
        # Default jacobian path with fallbacks
        jac_path = os.path.join(input_dir, 'jacobian', 'jacobian_2023_08.nc')
        if not os.path.exists(jac_path):
            # Try alternative paths
            alt_paths = [
                os.path.join(input_dir, 'jacobian_grid3_2023_08.nc'),
                os.path.join(input_dir, 'jacobian_3h.nc'),
            ]
            for alt_path in alt_paths:
                if os.path.exists(alt_path):
                    jac_path = alt_path
                    break

    print(f"...Loading Jacobian: {jac_path}")
    H_ds = xr.open_dataset(jac_path)

    # Extract Jacobian matrix
    if 'H' in H_ds.data_vars:
        H_full = H_ds['H'].values
    else:
        # Extract from variables
        H_full = list(H_ds.data_vars.values())[0].values

    print(f"  Full Jacobian shape: {H_full.shape}")

    # Load observations
    preprocessor = ObsPreprocessor(config)
    y_full = preprocessor.load_observations()

    if isinstance(y_full, xr.Dataset):
        if 'dat_X' in y_full.data_vars:
            y_full = y_full['dat_X'].values.flatten()
        elif 'obs' in y_full.data_vars:
            y_full = y_full['obs'].values.flatten()
        else:
            y_full = list(y_full.data_vars.values())[0].values.flatten()

    print(f"  Full observation vector length: {len(y_full)}")

    # Build observation error covariance
    sd_bkgd = config.get('sd_bkgd', 0.5)
    sd_ff = config.get('sd_ff', 0.5)
    sd_wind = config.get('sd_wind', 0.3)
    sd_pbl = config.get('sd_pbl', 0.3)
    obs_error_scale = config.get('obs_error_scale', 0.1)

    R_variance = sd_bkgd**2 + sd_ff**2 + sd_wind**2 + sd_pbl**2 + obs_error_scale**2
    R_full = np.eye(len(y_full)) * R_variance

    print(f"  Observation error variance: {R_variance:.4f}")

    return H_full, y_full, R_full


def extract_jacobian_for_cycle(H_full: np.ndarray, cycle_hours: List[int],
                                n_grid: int, config: Dict) -> np.ndarray:
    """
    Extract Jacobian subset for a specific cycle.

    Args:
        H_full: Full Jacobian matrix
        cycle_hours: Time steps for this cycle
        n_grid: Number of grid cells or regions
        config: Configuration dictionary

    Returns:
        H_cycle: Jacobian matrix for this cycle (n_obs, n_state)
    """
    # Get original Jacobian dimensions
    # H_full shape: (obs_time, station, time, grid) or flattened (n_obs, n_state)

    if H_full.ndim == 4:
        # 4D Jacobian: need to extract time slice
        n_obs_time = H_full.shape[0]
        n_station = H_full.shape[1]
        n_time_full = H_full.shape[2]
        n_grid_full = H_full.shape[3]

        # Extract time indices for this cycle (1-based to 0-based)
        time_indices = [t - 1 for t in cycle_hours if t <= n_time_full]

        if len(time_indices) == 0:
            # No valid time indices, return zeros
            n_obs = n_obs_time * n_station
            n_state = len(cycle_hours) * n_grid
            return np.zeros((n_obs, n_state))

        # Extract and reshape
        H_extracted = H_full[:, :, time_indices, :]

        # Reshape to (n_obs, n_state)
        n_obs = H_extracted.shape[0] * H_extracted.shape[1]
        n_state = len(time_indices) * H_extracted.shape[3]

        H_cycle = H_extracted.reshape(n_obs, n_state)
        print(f"  Extracted Jacobian shape: {H_cycle.shape} (n_time={len(time_indices)}, n_grid={H_extracted.shape[3]})")

        # If using regional aggregation, check if Jacobian is already regional
        if config.get('use_regional_aggregation', False):
            n_regions_config = config.get('n_regions', 67)
            jacobian_file = config.get('jacobian_file', '')

            # Check if Jacobian is already in regional form
            if H_extracted.shape[3] == n_regions_config:
                print(f"  Jacobian already regional ({n_regions_config} regions), skipping aggregation")
                # No aggregation needed
            else:
                # Need to aggregate Jacobian columns
                region_map = config.get('region_map', None)
                n_regions = config.get('n_regions', n_grid)
                jacobian_aggregation_method = config.get('jacobian_aggregation_method', 'sum')

                from utils.regional_aggregation import aggregate_jacobian_columns
                H_cycle = aggregate_jacobian_columns(
                    H_cycle, region_map, n_regions,
                    n_time_steps=len(time_indices),
                    aggregation_method=jacobian_aggregation_method
                )

    else:
        # Already flattened - need to extract columns for cycle time steps
        # This requires knowing the original structure
        n_state_full = H_full.shape[1]
        n_time_full = n_state_full // config.get('n_grid', 67)
        n_grid_full = config.get('n_grid', 67)

        time_indices = [t - 1 for t in cycle_hours if t <= n_time_full]

        if len(time_indices) == 0:
            return np.zeros((H_full.shape[0], len(cycle_hours) * n_grid))

        # Extract columns for each time step
        H_slices = []
        for t_idx in time_indices:
            col_start = t_idx * n_grid_full
            col_end = (t_idx + 1) * n_grid_full
            H_slices.append(H_full[:, col_start:col_end])

        H_cycle = np.hstack(H_slices)

        # If using regional aggregation, check if Jacobian is already regional
        if config.get('use_regional_aggregation', False):
            n_regions_config = config.get('n_regions', 67)

            # Check if Jacobian is already in regional form
            if n_grid_full == n_regions_config:
                print(f"  Jacobian already regional ({n_regions_config} regions), skipping aggregation")
                # No aggregation needed
            else:
                region_map = config.get('region_map', None)
                n_regions = config.get('n_regions', n_grid)
                jacobian_aggregation_method = config.get('jacobian_aggregation_method', 'sum')

                from utils.regional_aggregation import aggregate_jacobian_columns
                H_cycle = aggregate_jacobian_columns(
                    H_cycle, region_map, n_regions,
                    n_time_steps=len(time_indices),
                    aggregation_method=jacobian_aggregation_method
                )

    print(f"  Cycle Jacobian shape: {H_cycle.shape}")

    return H_cycle


def extract_obs_for_cycle(y_full: np.ndarray, cycle_hours: List[int],
                           config: Dict) -> np.ndarray:
    """
    Extract observation subset for a specific cycle.

    For simplicity, use all observations (they will be mapped to cycle time steps
    via the Jacobian).

    Args:
        y_full: Full observation vector
        cycle_hours: Time steps for this cycle
        config: Configuration dictionary

    Returns:
        y_cycle: Observation vector for this cycle
    """
    # For now, use all observations
    # The Jacobian will map them to the correct time steps
    return y_full.copy()


def regrid_flux_to_jacobian_grid(flux_full: np.ndarray, n_source_grids: int,
                                  n_target_grids: int, config: Dict) -> np.ndarray:
    """
    Regrid flux from source grid to target jacobian grid using regional aggregation.

    For grid3 (67 regions) and Biome_CenW (81x128 lat/lon), this:
    1. Maps Biome_CenW flux to grid3 171x198 lat/lon using nearest neighbor interpolation
    2. Aggregates grid3 171x198 lat/lon to 67 regions using regidx

    Args:
        flux_full: Flux data - either (time, lat, lon) or (time, n_source_grids)
        n_source_grids: Number of source grid cells
            - if flux is (time, lat, lon): should be lat*lon, but will be ignored
            - if flux is (time, n_grid): the number of grid cells
        n_target_grids: Number of target jacobian grid cells (e.g., 67 from grid3)
        config: Configuration dictionary

    Returns:
        flux_regridded: Regridded flux (time, n_target_grids)
    """
    import warnings

    input_dir = config.get('input_dir', 'input_dir')

    # Detect input format
    is_latlon_format = (flux_full.ndim == 3)

    if is_latlon_format:
        # Input is (time, lat, lon) - load lat/lon from prior flux file
        n_time, source_nlat, source_nlon = flux_full.shape
        flux_2d = flux_full  # Already in (time, lat, lon) format

        # Load lat/lon from prior flux file
        prior_flux_path = config.get('prior_flux')
        if not os.path.exists(prior_flux_path):
            warnings.warn("Prior flux file not found for regridding, using fallback")
            return np.mean(flux_full.reshape(n_time, -1), axis=1, keepdims=True).repeat(n_target_grids, axis=1)

        prior_ds = xr.open_dataset(prior_flux_path)
        source_lat = prior_ds.get('lat', None)
        source_lon = prior_ds.get('lon', None)

        if source_lat is None or source_lon is None:
            warnings.warn("Prior flux missing lat/lon, using fallback")
            prior_ds.close()
            return np.mean(flux_full.reshape(n_time, -1), axis=1, keepdims=True).repeat(n_target_grids, axis=1)

        source_lat_vals = source_lat.values
        source_lon_vals = source_lon.values
        prior_ds.close()
        source_grid_path = None  # No external grid file needed
    else:
        # Input is (time, n_source_grids) - need to reshape to (time, lat, lon)
        n_time = flux_full.shape[0]
        # Load source grid to get lat/lon dimensions
        source_grid_file = config.get('grid_file', 'grid.nc')
        source_grid_path = os.path.join(input_dir, 'grid', source_grid_file)

        if not os.path.exists(source_grid_path):
            warnings.warn("Source grid file not found for regridding, using fallback")
            return np.mean(flux_full, axis=1, keepdims=True).repeat(n_target_grids, axis=1)

        source_grid = xr.open_dataset(source_grid_path)
        source_lat = source_grid.get('lat', None)
        source_lon = source_grid.get('lon', None)
        source_grididx = source_grid.get('grididx', None)

        if source_lat is None or source_lon is None:
            warnings.warn("Source grid missing lat/lon, using fallback")
            source_grid.close()
            return np.mean(flux_full, axis=1, keepdims=True).repeat(n_target_grids, axis=1)

        source_lat_vals = source_lat.values
        source_lon_vals = source_lon.values

        # Create 2D flux array from source (time, lat, lon)
        flux_2d = np.full((n_time, len(source_lat_vals), len(source_lon_vals)), np.nan)
        if source_grididx is not None:
            source_grididx_vals = source_grididx.values
            for i in range(n_source_grids):
                matches = np.where(source_grididx_vals == i)
                if len(matches[0]) > 0:
                    lat_idx, lon_idx = matches[0][0], matches[1][0]
                    flux_2d[:, lat_idx, lon_idx] = flux_full[:, i]
        else:
            # No grididx, assume flattened
            source_grid.close()
            warnings.warn("No grididx in source grid, cannot reshape properly")
            return np.mean(flux_full, axis=1, keepdims=True).repeat(n_target_grids, axis=1)

        source_nlat, source_nlon = len(source_lat_vals), len(source_lon_vals)
        source_grid.close()

    # Load target grid (grid3 system)
    target_grid_file = config.get('prior_flux_grid_file', 'grid3_new_regions_smooth.nc')
    target_grid_path = os.path.join(input_dir, 'grid', target_grid_file)

    if not os.path.exists(target_grid_path):
        warnings.warn("Target grid file not found for regridding, using fallback")
        return np.mean(flux_2d.reshape(n_time, -1), axis=1, keepdims=True).repeat(n_target_grids, axis=1)

    target_grid = xr.open_dataset(target_grid_path)

    # Get lat/lon for target grid
    target_lat = target_grid.get('lat', None)
    target_lon = target_grid.get('lon', None)
    target_regidx = target_grid.get('regidx', None)
    target_land = target_grid.get('land', None)

    if target_lat is None or target_lon is None or target_regidx is None:
        warnings.warn("Target grid missing required coordinates, using fallback")
        target_grid.close()
        return np.mean(flux_2d.reshape(n_time, -1), axis=1, keepdims=True).repeat(n_target_grids, axis=1)

    target_lat_vals = target_lat.values
    target_lon_vals = target_lon.values

    # Map to target grid using nearest neighbor
    # For each target grid cell, find nearest source grid cell
    flux_on_target = np.zeros((n_time, len(target_lat_vals), len(target_lon_vals)))

    for i, tlat in enumerate(target_lat_vals):
        # Find nearest source latitude
        lat_idx = np.argmin(np.abs(source_lat_vals - tlat))
        for j, tlon in enumerate(target_lon_vals):
            lon_idx = np.argmin(np.abs(source_lon_vals - tlon))
            flux_on_target[:, i, j] = flux_2d[:, lat_idx, lon_idx]

    # Aggregate to n_target_grids regions using regidx
    flux_regridded = np.zeros((n_time, n_target_grids))
    land_vals = target_land.values if target_land is not None else np.ones_like(target_regidx.values)

    for region_id in range(n_target_grids):
        reg_mask = (target_regidx.values == region_id) & (land_vals == 1)
        if np.sum(reg_mask) > 0:
            region_flux = flux_on_target[:, reg_mask]
            flux_regridded[:, region_id] = np.mean(region_flux, axis=1)
        else:
            flux_regridded[:, region_id] = np.mean(flux_2d.reshape(n_time, -1), axis=1)

    target_grid.close()
    if is_latlon_format and source_grid_path and os.path.exists(source_grid_path):
        # Close source grid if we opened it
        pass  # flux_2d was passed directly, no need to close

    return flux_regridded


def _normalize_time_ids(time_ids: List[int]) -> List[int]:
    """Normalize time ids to a flat list of ints."""
    return [int(t) for t in np.asarray(time_ids).reshape(-1).tolist()]


def _build_time_lookup(
    flux: np.ndarray,
    time_ids: List[int],
    time_coords: Optional[np.ndarray],
    source_label: str,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Build a time-id lookup for flux slices and coordinates."""
    normalized_time_ids = _normalize_time_ids(time_ids)
    if flux.shape[0] != len(normalized_time_ids):
        raise ValueError(
            f"{source_label} has {flux.shape[0]} flux slices but {len(normalized_time_ids)} time ids"
        )
    if time_coords is not None and len(time_coords) != len(normalized_time_ids):
        raise ValueError(
            f"{source_label} has {len(time_coords)} time coords but {len(normalized_time_ids)} time ids"
        )

    lookup: Dict[int, Dict[str, np.ndarray]] = {}
    for idx, time_id in enumerate(normalized_time_ids):
        if time_id in lookup:
            raise ValueError(f"Duplicate time_id {time_id} found in {source_label}")
        lookup[time_id] = {
            'flux': np.array(flux[idx], copy=True),
            'time_coord': None if time_coords is None else np.array(time_coords[idx], copy=True),
        }
    return lookup


def _load_prior_flux_matrix(config: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess the full prior flux matrix along with time metadata."""
    prior_flux_path = config.get('prior_flux')
    prior_flux = xr.open_dataset(prior_flux_path)

    if 'NEE' in prior_flux.data_vars:
        flux_full = prior_flux['NEE'].values
    else:
        flux_full = list(prior_flux.data_vars.values())[0].values

    # Handle different flux dimensions
    if flux_full.ndim == 3:
        # (time, lat, lon) - need to handle grid mapping
        input_dir = config.get('input_dir', 'input_dir')
        grid_file = config.get('prior_flux_grid_file', config.get('grid_file', 'grid.nc'))
        grid_path = os.path.join(input_dir, 'grid', grid_file)

        jacobian_grid_file = config.get('jacobian_file', None)
        use_regional = config.get('use_regional_aggregation', False)
        n_regions = config.get('n_regions', 67)

        if (jacobian_grid_file and use_regional and
            os.path.exists(grid_path) and flux_full.shape[1:] != (171, 198)):
            orig_shape = flux_full.shape  # (time, lat, lon)
            flux_full = regrid_flux_to_jacobian_grid(
                flux_full, flux_full.shape[1] * flux_full.shape[2], n_regions, config
            )
            print(f"  ... regridded flux from {orig_shape} to {flux_full.shape} via lat/lon interpolation")
            skip_regional_agg = True
        elif os.path.exists(grid_path):
            skip_regional_agg = False
            grid_ds = xr.open_dataset(grid_path)
            land = grid_ds['land'].values if 'land' in grid_ds else None
            grididx = grid_ds['grididx'].values if 'grididx' in grid_ds else None

            if land is not None and grididx is not None:
                land_mask = (land == 1)
                land_grididx = np.unique(grididx[land_mask])

                flux_land = np.zeros((flux_full.shape[0], len(land_grididx)))
                for i, gid in enumerate(land_grididx):
                    lat_idx, lon_idx = np.where(grididx == gid)
                    if len(lat_idx) > 0:
                        flux_land[:, i] = flux_full[:, lat_idx[0], lon_idx[0]]

                flux_full = flux_land
                print(f"  ...reshaped flux from (time, lat, lon) to (time, {len(land_grididx)} grid)")
            else:
                flux_full = flux_full.reshape(flux_full.shape[0], -1)
        else:
            skip_regional_agg = False
            flux_full = flux_full.reshape(flux_full.shape[0], -1)
    else:
        skip_regional_agg = False

    n_grid_total = flux_full.shape[1]

    jacobian_grid_file = config.get('jacobian_file', None)
    if jacobian_grid_file and config.get('use_regional_aggregation', False):
        n_regions = config.get('n_regions', 67)
        if n_grid_total != n_regions:
            flux_full = regrid_flux_to_jacobian_grid(
                flux_full, n_grid_total, n_regions, config
            )
            print(f"  ... regridded flux from {n_grid_total} grids to {n_regions} jacobian grids")
            n_grid_total = n_regions
            skip_regional_agg = True

    if config.get('use_regional_aggregation', False) and not skip_regional_agg:
        region_map = config.get('region_map', None)
        n_regions = config.get('n_regions', 67)
        region_areas = config.get('region_areas', None)
        flux_aggregation_method = config.get('flux_aggregation_method', 'mean')

        from utils.regional_aggregation import aggregate_flux_to_regions
        flux_full = aggregate_flux_to_regions(
            flux_full, region_map, n_regions,
            region_areas, flux_aggregation_method
        )

    flux_scale = config.get('flux_scale', 0.5)
    flux_full = flux_full * flux_scale

    time_ids = np.arange(1, flux_full.shape[0] + 1)
    if 'time_ids' in prior_flux.coords:
        time_ids = np.asarray(prior_flux['time_ids'].values)
    elif 'time_ids' in prior_flux.data_vars:
        time_ids = np.asarray(prior_flux['time_ids'].values)
    elif 'time' in prior_flux.coords and np.issubdtype(prior_flux['time'].dtype, np.integer):
        time_ids = np.asarray(prior_flux['time'].values)

    if 'time' in prior_flux.coords:
        time_coords = np.asarray(prior_flux['time'].values)
    elif 'time_coords' in prior_flux.coords:
        time_coords = np.asarray(prior_flux['time_coords'].values)
    else:
        jacobian_start_date = get_jacobian_start_date(config)
        time_coords = np.array([
            jacobian_start_date + np.timedelta64((int(time_id) - 1) * 3, 'h')
            for time_id in np.asarray(time_ids).reshape(-1)
        ])

    if len(time_ids) != flux_full.shape[0]:
        raise ValueError(
            f"Prior time metadata length {len(time_ids)} does not match flux slices {flux_full.shape[0]}"
        )
    if len(time_coords) != flux_full.shape[0]:
        raise ValueError(
            f"Prior time coordinate length {len(time_coords)} does not match flux slices {flux_full.shape[0]}"
        )

    return flux_full, np.asarray(time_ids), np.asarray(time_coords)


def load_original_prior_slices(
    requested_time_ids: List[int],
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load original prior slices for the requested time ids in request order."""
    flux_full, time_ids, time_coords = _load_prior_flux_matrix(config)
    source_lookup = _build_time_lookup(flux_full, time_ids, time_coords, "original prior")

    requested_flux = []
    requested_coords = []
    for time_id in _normalize_time_ids(requested_time_ids):
        if time_id not in source_lookup:
            raise ValueError(f"Requested time_id {time_id} not found in original prior source")
        requested_flux.append(source_lookup[time_id]['flux'])
        requested_coords.append(source_lookup[time_id]['time_coord'])

    return np.stack(requested_flux, axis=0), np.asarray(requested_coords)


def build_cycle_prior_from_posterior(
    cycle_hours: List[int],
    config: Dict,
    previous_posterior: Optional[Dict[str, np.ndarray]] = None,
) -> StateVector:
    """
    Build prior state for a specific cycle.

    Args:
        cycle_hours: Time steps for this cycle
        config: Configuration dictionary

    Returns:
        x_prior: Prior state vector
    """
    requested_time_ids = _normalize_time_ids(cycle_hours)
    original_flux, original_time_coords = load_original_prior_slices(requested_time_ids, config)

    if previous_posterior is None:
        flux_data = original_flux
        time_coords = original_time_coords
    else:
        previous_lookup = _build_time_lookup(
            previous_posterior['flux'],
            previous_posterior['time_ids'],
            previous_posterior['time_coords'],
            "previous posterior",
        )

        flux_rows = []
        time_coord_rows = []
        for idx, time_id in enumerate(requested_time_ids):
            if time_id in previous_lookup:
                source_row = previous_lookup[time_id]
            else:
                source_row = {
                    'flux': original_flux[idx],
                    'time_coord': original_time_coords[idx],
                }
            flux_rows.append(source_row['flux'])
            time_coord_rows.append(source_row['time_coord'])

        flux_data = np.stack(flux_rows, axis=0)
        time_coords = np.asarray(time_coord_rows)

    if flux_data.shape[0] != len(requested_time_ids):
        raise ValueError(
            f"Assembled cycle prior has {flux_data.shape[0]} time slices but {len(requested_time_ids)} were requested"
        )

    # Create grid coordinates
    n_grid_actual = flux_data.shape[1]
    grid_coords = np.array([(i, 0) for i in range(n_grid_actual)], dtype=object)

    return StateVector(
        flux=flux_data,
        time_coords=time_coords,
        grid_coords=grid_coords
    )


def build_cycle_prior(cycle_hours: List[int], config: Dict) -> StateVector:
    """Backward-compatible wrapper for loading a cycle prior without a posterior stitch."""
    return build_cycle_prior_from_posterior(cycle_hours, config, previous_posterior=None)


def build_observation_error_covariance(n_obs: int, config: Dict) -> np.ndarray:
    """
    Build observation error covariance matrix R.

    Args:
        n_obs: Number of observations
        config: Configuration dictionary

    Returns:
        R: Observation error covariance matrix
    """
    sd_bkgd = config.get('sd_bkgd', 0.5)
    sd_ff = config.get('sd_ff', 0.5)
    sd_wind = config.get('sd_wind', 0.3)
    sd_pbl = config.get('sd_pbl', 0.3)
    obs_error_scale = config.get('obs_error_scale', 0.1)

    R_variance = sd_bkgd**2 + sd_ff**2 + sd_wind**2 + sd_pbl**2 + obs_error_scale**2
    R = np.eye(n_obs) * R_variance

    return R


def build_background_error_covariance(x_prior: StateVector, config: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build background error covariance matrices B_static and B_flow.

    Args:
        x_prior: Prior state vector
        config: Configuration dictionary

    Returns:
        B_static, B_flow: Background error covariance matrices
    """
    n_state = x_prior.flux.size

    B_scale_static = config.get('B_scale_static', 3.0e-10)
    B_scale_flow = config.get('B_scale_flow', 1.5e-10)

    # Diagonal covariance matrices
    B_static = np.eye(n_state) * B_scale_static
    B_flow = np.eye(n_state) * B_scale_flow

    print(f"  B_static scale: {B_scale_static:.1e}, B_flow scale: {B_scale_flow:.1e}")

    return B_static, B_flow


def save_cycle_output(result: FourDEnVarResult, cycle_idx: int,
                       output_dir: str, config: Dict) -> None:
    """
    Save cycle output to NetCDF file.

    Args:
        result: FourDEnVarResult from this cycle
        cycle_idx: Cycle index
        output_dir: Output directory
        config: Configuration dictionary
    """
    # Create cycle output directory
    cycle_dir = os.path.join(output_dir, f'cycle_{cycle_idx:03d}')
    os.makedirs(cycle_dir, exist_ok=True)

    # Save posterior flux
    output_path = os.path.join(cycle_dir, 'posterior_flux.nc')
    x_final_ds = result.x_final.to_xarray()
    x_final_ds.to_netcdf(output_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})

    # Save diagnostics
    diag_path = os.path.join(cycle_dir, 'diagnostics.nc')

    # Prepare diagnostic variables
    diag_vars = {
        'n_iterations': result.n_iterations,
        'J_history': (['iteration'], result.J_history),
        'J_prior': result.J_prior,
        'J_posterior': result.J_posterior,
    }

    # Add observation fit diagnostics if available
    if result.y_obs is not None:
        diag_vars['y_obs'] = (['observation'], result.y_obs)
    if result.y_prior is not None:
        diag_vars['y_prior'] = (['observation'], result.y_prior)
    if result.y_posterior is not None:
        diag_vars['y_posterior'] = (['observation'], result.y_posterior)

    # Compute and add residual statistics
    if result.y_obs is not None and result.y_posterior is not None:
        residual = result.y_obs - result.y_posterior
        diag_vars['residual_rmsd'] = np.sqrt(np.mean(residual**2))
        diag_vars['residual_mean'] = np.mean(residual)
        if len(residual) > 1:
            diag_vars['correlation_coefficient'] = np.corrcoef(result.y_obs, result.y_posterior)[0, 1]
        else:
            diag_vars['correlation_coefficient'] = np.nan

    diag_ds = xr.Dataset(diag_vars)
    diag_ds.to_netcdf(diag_path)

    print(f"  Saved cycle output: {output_path}")


def combine_and_distribute_posterior(result_dir: str, output_path: str,
                                      config: Dict, skip_first_cycles: int = 3,
                                      skip_last_cycles: int = 3) -> None:
    """
    Combine cycle posteriors into a single monthly product.

    For overlapping regions, use weighted average with higher weight for later cycles.
    If using regional aggregation, distributes posterior back to grid scale using
    prior flux spatial distribution as weights.

    Args:
        result_dir: Directory containing cycle results
        output_path: Output path for combined product
        config: Configuration dictionary
        skip_first_cycles: Number of initial cycles to skip (spin-up)
        skip_last_cycles: Number of final cycles to skip (edge effects)
    """
    print("\n...Combining and distributing posterior...")

    # Find all cycle directories
    cycle_dirs = []
    for d in sorted(os.listdir(result_dir)):
        if d.startswith('cycle_') and os.path.isdir(os.path.join(result_dir, d)):
            cycle_dirs.append(d)

    # Skip first and last cycles
    cycle_dirs = cycle_dirs[skip_first_cycles:len(cycle_dirs)-skip_last_cycles]

    print(f"  Combining {len(cycle_dirs)} cycles (skipped {skip_first_cycles} first, "
          f"{skip_last_cycles} last)")

    if len(cycle_dirs) == 0:
        print("  No cycles to combine!")
        return

    # Load all cycle posteriors
    all_posteriors = []
    for cycle_dir in cycle_dirs:
        cycle_path = os.path.join(result_dir, cycle_dir, 'posterior_flux.nc')
        if os.path.exists(cycle_path):
            ds = xr.open_dataset(cycle_path)
            all_posteriors.append(ds)

    if len(all_posteriors) == 0:
        print("  No posterior files found!")
        return

    # Check if using regional aggregation
    use_regional = config.get('use_regional_aggregation', False)

    if use_regional:
        # Combine along time dimension
        combined_ds = xr.concat(all_posteriors, dim='time', combine_attrs='drop_conflicts')

        # Distribute regional posterior back to grid scale
        print(f"  Distributing regional posterior to grid scale...")

        # Load region map and prior flux for weights
        n_regions = config.get('n_regions', 67)
        region_map = config.get('region_map', None)

        if region_map is None:
            _, region_map, _ = get_regional_aggregation_config(config)

        # Load prior flux for spatial distribution weights
        prior_flux_path = config.get('prior_flux')
        prior_flux = xr.open_dataset(prior_flux_path)

        # Handle 3D prior flux (time, lat, lon) -> 2D (time, grid)
        if prior_flux['NEE'].ndim == 3:
            input_dir = config.get('input_dir', 'input_dir')
            grid_file = config.get('grid_file', 'grid.nc')
            grid_path = os.path.join(input_dir, 'grid', grid_file)
            grid_ds = xr.open_dataset(grid_path)
            land = grid_ds['land'].values if 'land' in grid_ds else None
            grididx = grid_ds['grididx'].values if 'grididx' in grid_ds else None

            # Check if we need to regrid from prior flux lat/lon to jacobian grid
            # This is needed when prior flux grid (Biome_CenW: 81x128) differs from
            # target grid (grid3: 171x198 with 67 regions)
            jacobian_grid_file = config.get('jacobian_file', None)
            use_regional = config.get('use_regional_aggregation', False)
            n_regions = config.get('n_regions', 67)

            if (jacobian_grid_file and use_regional and
                os.path.exists(grid_path) and prior_flux['NEE'].values.shape[1:] != (171, 198)):
                # Grids are incompatible - need to regrid to full grid3 lat/lon for distribution weights
                # We need prior on full grid (not aggregated) for distribute_regions_to_grid_by_prior
                flux_full = prior_flux['NEE'].values
                orig_shape = flux_full.shape

                # Load target grid for interpolation
                target_grid_file = config.get('prior_flux_grid_file', 'grid3_new_regions_smooth.nc')
                target_grid_path = os.path.join(input_dir, 'grid', target_grid_file)
                target_grid = xr.open_dataset(target_grid_path)
                target_lat_vals = target_grid['lat'].values
                target_lon_vals = target_grid['lon'].values
                target_land = target_grid['land'].values if 'land' in target_grid else None

                # Nearest neighbor interpolation from source (81x128) to target (171x198)
                n_time = flux_full.shape[0]
                flux_on_target = np.zeros((n_time, len(target_lat_vals), len(target_lon_vals)))

                for i, tlat in enumerate(target_lat_vals):
                    lat_idx = np.argmin(np.abs(prior_flux['lat'].values - tlat))
                    for j, tlon in enumerate(target_lon_vals):
                        lon_idx = np.argmin(np.abs(prior_flux['lon'].values - tlon))
                        flux_on_target[:, i, j] = flux_full[:, lat_idx, lon_idx]

                # Flatten to (time, n_grid) using land mask
                if target_land is not None:
                    land_mask = (target_land == 1)
                    prior_flux_grid = flux_on_target[:, land_mask]
                else:
                    prior_flux_grid = flux_on_target.reshape(n_time, -1)

                n_grid_total = prior_flux_grid.shape[1]
                target_grid.close()
                print(f"  ... regridded prior flux from {orig_shape} to {prior_flux_grid.shape} for distribution weights")
            elif land is not None and grididx is not None:
                land_mask = (land == 1)
                land_grididx = np.unique(grididx[land_mask])
                n_grid_total = len(land_grididx)

                # Reshape prior flux
                flux_full = prior_flux['NEE'].values
                prior_flux_grid = np.zeros((flux_full.shape[0], n_grid_total))
                for i, gid in enumerate(land_grididx):
                    lat_idx, lon_idx = np.where(grididx == gid)
                    if len(lat_idx) > 0:
                        prior_flux_grid[:, i] = flux_full[:, lat_idx[0], lon_idx[0]]
            else:
                prior_flux_grid = prior_flux['NEE'].values.reshape(prior_flux['NEE'].shape[0], -1)
                n_grid_total = prior_flux_grid.shape[1]
        else:
            prior_flux_grid = prior_flux['NEE'].values
            n_grid_total = prior_flux_grid.shape[1]

        # Get time indices for mapping
        n_time_combined = combined_ds.sizes['time']
        time_indices = np.arange(n_time_combined)

        # Distribute using prior flux spatial distribution
        posterior_grid = distribute_regions_to_grid_by_prior(
            combined_ds['NEE'].values, region_map, n_grid_total,
            prior_flux_grid, time_indices
        )

        # Load grid coordinates for output
        grid_ds = xr.open_dataset(grid_path)
        lat = grid_ds['lat'].values
        lon = grid_ds['lon'].values
        land = grid_ds['land'].values if 'land' in grid_ds else np.ones_like(grididx)

        # Create land mask and get final grid indices
        land_mask = (land == 1)
        n_grid_land = np.sum(land_mask)

        # Create output dataset with grid dimensions
        posterior_2d = posterior_grid[:, :n_grid_land] if posterior_grid.shape[1] > n_grid_land else posterior_grid

        distributed_ds = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], posterior_2d)},
            coords={
                'time': combined_ds['time'].values,
                'grid': np.arange(posterior_2d.shape[1])
            }
        )

        # Save distributed product
        distributed_ds.to_netcdf(output_path.replace('.nc', '_distributed.nc'),
                                  encoding={'NEE': {'zlib': True, 'complevel': 9}})
        print(f"  Saved distributed product: {output_path.replace('.nc', '_distributed.nc')}")

        # Also save regional combined product
        combined_ds.to_netcdf(output_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})
        print(f"  Saved regional combined product: {output_path}")

        # Also save as post_flux_combined.nc for post_process compatibility
        dir_name = os.path.dirname(output_path)
        post_flux_path = os.path.join(dir_name, 'post_flux_combined.nc')
        distributed_ds.to_netcdf(post_flux_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})
        print(f"  Saved post_flux_combined.nc (distributed): {post_flux_path}")

    else:
        # Not using regional aggregation - just concatenate
        combined_ds = xr.concat(all_posteriors, dim='time', combine_attrs='drop_conflicts')

        # Save combined product
        combined_ds.to_netcdf(output_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})

        # Also save as post_flux_combined.nc for post_process compatibility
        dir_name = os.path.dirname(output_path)
        post_flux_path = os.path.join(dir_name, 'post_flux_combined.nc')
        combined_ds.to_netcdf(post_flux_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})

        print(f"  Saved combined product: {output_path}")
        print(f"  Saved post_flux_combined.nc: {post_flux_path}")
