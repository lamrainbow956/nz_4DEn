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
import json
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import haversine_distances

from .engine import FourDEnVarEngine, FourDEnVarResult
from .core.state_vector import StateVector
from .core.localization_4d import Localization4DOperator
from .core.hybrid_covariance import HybridCovariance
from .core.optimizer import Optimizer4DEnVar, OptimizeResult
from .core.cost_function import CostFunction4DEnVar
from .bias.scalar_bias import ScalarBiasModel
from .late_temporal_aggregation import build_cycle_observation_aggregation_matrix
from .hourly_native_response import build_hourly_native_response_source_for_cycle
from .raw_observation_operator import build_region_shape_operator
from utils.regional_aggregation import (
    get_regional_aggregation_config,
    get_regional_redistribution_config,
    aggregate_flux_to_regions,
    expand_regions_to_grid,
    distribute_regions_to_grid_by_prior,
    convert_region_map_to_shape_operator_regions,
    resolve_flux_aggregation_method,
    resolve_flux_redistribution_method,
)
from construct_jacobian import (
    construct_jacobian,
    generate_jacobian_if_needed,
    resolve_jacobian_path,
    validate_jacobian_dimensions,
    validate_jacobian_semantics,
)

HOURLY_NATIVE_RESPONSE_SOURCE_PATH = "hourly_native_response"
DEPRECATED_RUNTIME_SWITCHES = (
    "use_late_temporal_aggregation",
    "use_raw_observation_operator",
)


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
    jac_path = resolve_jacobian_path(config)
    if not os.path.exists(jac_path):
        raise FileNotFoundError(f"Jacobian file not found: {jac_path}")

    jac = xr.open_dataset(jac_path)
    try:
        if 'obs_time' in jac.sizes:
            return int(jac.sizes['obs_time'])
        if 'time' in jac.sizes:
            return int(jac.sizes['time'])
    finally:
        jac.close()

    raise ValueError(f"Jacobian file missing obs_time/time dimensions: {jac_path}")


def sync_window_length_with_jacobian(config):
    """
    Ensure the cycling state window matches the Jacobian time dimension.

    If the Jacobian lag dimension disagrees with config['window_length'], prefer the
    Jacobian. The Jacobian defines the actual state dimension seen by the observation
    operator, so truncating it back to a stale window_length silently drops response lags.
    """
    jac_path = resolve_jacobian_path(config)

    if not os.path.exists(jac_path):
        return config

    jac = xr.open_dataset(jac_path)
    try:
        jac_window_length = jac.sizes.get('time')
    finally:
        jac.close()

    if jac_window_length is None:
        return config

    configured_window_length = config.get('window_length')
    if configured_window_length != jac_window_length:
        print(
            f"  Overriding window_length from {configured_window_length} "
            f"to Jacobian time dimension {jac_window_length}"
        )
        config['window_length'] = jac_window_length
    return config


def get_n_grid_from_jacobian(config):
    """
    Get the number of grid cells/regions from the Jacobian file.
    For regional aggregation mode, returns n_regions (state dimension).

    Args:
        config: Configuration dictionary

    Returns:
        n_grid: Number of grid cells/regions (state dimension)
    """
    jac_path = resolve_jacobian_path(config)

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


def get_native_jacobian_grid_count(config: Dict) -> int:
    """
    Return the native Jacobian grid count before any runtime regional aggregation.

    For grid3 cycling this is the column count stored in the Jacobian file, e.g. 67.
    The state dimension may be smaller when a custom region_map merges those native
    columns at runtime.
    """
    jac_path = resolve_jacobian_path(config)

    if not os.path.exists(jac_path):
        raise FileNotFoundError(f"Jacobian file not found: {jac_path}")

    jac = xr.open_dataset(jac_path)
    try:
        if 'grid' not in jac.sizes:
            raise ValueError(f"Jacobian file does not have 'grid' dimension: {jac_path}")
        return int(jac.sizes['grid'])
    finally:
        jac.close()


def load_native_region_ids_from_region_map_file(config: Dict) -> List[int]:
    """
    Load native region IDs from a custom `native_region` map when available.
    """
    region_map_file = config.get('region_map_file')
    if not region_map_file:
        return []

    if not os.path.isabs(region_map_file):
        candidate = os.path.join(config.get('workflow_dir', ''), region_map_file)
        if os.path.exists(candidate):
            region_map_file = candidate
        else:
            region_map_file = os.path.join(config.get('input_dir', ''), region_map_file)

    if not os.path.exists(region_map_file):
        return []

    with open(region_map_file, 'r', encoding='utf-8') as f:
        region_data = json.load(f)

    if str(region_data.get('index_space', '')).strip().lower() != 'native_region':
        return []

    if 'native_regions' in region_data:
        return [int(r) for r in region_data['native_regions']]

    region_map = region_data.get('region_map', {})
    return sorted({int(region_id) for members in region_map.values() for region_id in members})


def get_jacobian_start_date(config):
    """
    Get the start date from the Jacobian file's obs_time coordinate.

    Args:
        config: Configuration dictionary

    Returns:
        start_date: np.datetime64 of the first observation time
    """
    if 'jacobian_start_date' in config and config['jacobian_start_date'] is not None:
        return np.datetime64(config['jacobian_start_date'])

    jac_path = resolve_jacobian_path(config)

    if not os.path.exists(jac_path):
        raise FileNotFoundError(f"Jacobian file not found: {jac_path}")

    jac = xr.open_dataset(jac_path)

    if 'obs_time' in jac.coords:
        return jac['obs_time'].values[0]
    if 'time' in jac.coords:
        return jac['time'].values[0]
    raise ValueError(f"Jacobian missing obs_time/time coordinates: {jac_path}")


def get_cycle_window_length(config: Dict) -> int:
    """
    Get the number of lag bins seen by each individual observation.

    Prefer the synchronized Jacobian `window_length` when available. Otherwise derive it
    from the configured backward window and aggregation interval.
    """
    window_length = config.get('window_length')
    if window_length is not None:
        return int(window_length)

    timestep_hours = get_cycle_timestep_hours(config)
    backward_periods = int(config.get('backward_periods', timestep_hours))
    return max(1, int(np.ceil(backward_periods / timestep_hours)))


def get_cycle_state_times(cycle_hours: List[int], config: Dict) -> np.ndarray:
    """
    Return the absolute state timestamps represented by a cycling window.

    The cycling state spans the union of all rolling backward windows touched by the
    cycle's observations.
    """
    if len(cycle_hours) == 0:
        return np.array([], dtype='datetime64[ns]')

    jacobian_start_date = get_jacobian_start_date(config)
    timestep_hours = get_cycle_timestep_hours(config)
    lag_bins = get_cycle_window_length(config)
    backward_periods = int(config.get('backward_periods', lag_bins * timestep_hours))

    first_obs_time = jacobian_start_date + np.timedelta64((cycle_hours[0] - 1) * timestep_hours, 'h')
    state_start_time = first_obs_time - np.timedelta64(backward_periods, 'h')
    n_state_bins = lag_bins + len(cycle_hours) - 1

    return np.array(
        [
            state_start_time + np.timedelta64(idx * timestep_hours, 'h')
            for idx in range(n_state_bins)
        ],
        dtype='datetime64[ns]',
    )


def get_obs_time_for_cycle_hour(cycle_hour: int, config: Dict) -> np.datetime64:
    """
    Convert a 1-based cycle hour index into the corresponding observation timestamp.
    """
    jacobian_start_date = get_jacobian_start_date(config)
    timestep_hours = get_cycle_timestep_hours(config)
    return jacobian_start_date + np.timedelta64((cycle_hour - 1) * timestep_hours, 'h')


def aggregate_flux_to_cycle_state_times(
    flux_full: np.ndarray,
    source_time_coords: np.ndarray,
    state_times: np.ndarray,
    timestep_hours: int,
) -> np.ndarray:
    """
    Aggregate source flux data onto the absolute cycle state timestamps.

    For hourly prior flux this performs a mean over each aggregated interval; for already
    aggregated data it reduces to selecting the matching bin.
    """
    if len(state_times) == 0:
        return np.zeros((0, flux_full.shape[1]))

    source_times = np.asarray(source_time_coords).astype('datetime64[ns]')
    aggregated = np.zeros((len(state_times), flux_full.shape[1]), dtype=float)

    for idx, state_time in enumerate(state_times):
        interval_end = state_time + np.timedelta64(timestep_hours, 'h')
        in_window = (source_times >= state_time) & (source_times < interval_end)
        if not np.any(in_window):
            raise ValueError(
                f"No prior flux data found for cycle state interval "
                f"{state_time} to {interval_end}"
            )
        aggregated[idx, :] = np.nanmean(flux_full[in_window, :], axis=0)

    return aggregated


def reject_deprecated_runtime_switches(config: Dict) -> None:
    """
    Hard-cut legacy runtime switches from the FourDEnVar cycling path.
    """
    deprecated = [key for key in DEPRECATED_RUNTIME_SWITCHES if key in config]
    if deprecated:
        quoted = ", ".join(f"'{key}'" for key in deprecated)
        raise ValueError(
            f"Found deprecated runtime switch {quoted}. "
            "FourDEnVar cycling now always uses hourly_native_response."
        )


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
    reject_deprecated_runtime_switches(config)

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
    sync_window_length_with_jacobian(config)
    print(f"  Jacobian grid dimension: {n_grid_jac}")
    print(f"  Jacobian start date: {jacobian_start_date}")

    # Update config with validated n_grid
    config['n_grid'] = n_grid_jac

    # 1. Compute number of cycles and window boundaries
    n_time_steps = get_n_time_steps(config)
    jac_path = resolve_jacobian_path(config)
    jac = xr.open_dataset(jac_path)
    try:
        validate_jacobian_semantics(jac, config, expected_obs_steps=n_time_steps)
    finally:
        jac.close()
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
        config['native_region_ids'] = load_native_region_ids_from_region_map_file(config)
        example_cycle_hours = compute_cycle_hours(1, config, n_time_steps)
        state_bins = len(get_cycle_state_times(example_cycle_hours, config))
        print(f"  State dimension: {n_regions} regions x {state_bins} bins = {n_regions * state_bins} variables")
    else:
        n_grid = n_grid_original

    print(f"...Cycling configuration:")
    print(f"      window_length: {config.get('window_length', 6)} time steps")
    print(f"      cycle_interval: {config.get('cycle_interval', 2)} time steps")
    print(f"      n_cycles: {n_cycles}")
    print(f"      n_time_steps: {n_time_steps}")
    print(f"      n_grid: {n_grid} {'regions' if use_regional else 'grids'}")

    all_cycle_results = []  # Store all cycle results
    previous_posterior = None  # Store posterior from previous cycle for cycling prior

    # Load Jacobian once (will be sliced per cycle)
    H_full, y_full, R_full = load_all_observations(config)
    config = dict(config)
    if H_full.ndim == 4:
        config['_n_station_from_jacobian'] = int(H_full.shape[1])

    for cycle_idx in range(1, n_cycles + 1):
        print(f"\n...Running Cycle {cycle_idx}/{n_cycles}...")

        # 2. Compute current window time step range
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        print(f"      Cycle {cycle_idx} time steps: {cycle_hours[0]}-{cycle_hours[-1]} "
              f"({len(cycle_hours)} time steps)")

        # 3. Build prior state for this cycle
        # Use posterior from previous cycle as prior (cycling mode)
        # For cycle 1, use the original prior flux from file
        if previous_posterior is not None:
            x_prior = build_cycle_prior_from_posterior(cycle_hours, previous_posterior, config)
            print(f"  Using posterior from cycle {cycle_idx-1} as prior")
        else:
            x_prior = build_cycle_prior(cycle_hours, config)
            print(f"  Using original prior flux from file (cycle 1)")

        # 4. Build the hourly native response source for this cycle.
        region_shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
        native_state_flux = build_native_state_flux_for_cycle(
            x_prior=x_prior,
            cycle_hours=cycle_hours,
            config=config,
            region_shape_operator=region_shape_operator,
        )
        hourly_local_h = build_hourly_native_response_source_for_cycle(
            config=config,
            cycle_hours=cycle_hours,
            jacobian_start_date=jacobian_start_date,
            native_state_flux=native_state_flux,
            state_times=np.asarray(x_prior.time_coords, dtype='datetime64[ns]'),
            dilution_dir=config.get('dilution_dir'),
        )
        h_full_hourly = np.zeros(
            (
                max(cycle_hours),
                hourly_local_h.shape[1],
                hourly_local_h.shape[2],
                hourly_local_h.shape[3],
            ),
            dtype=float,
        )
        for obs_idx, cycle_hour in enumerate(cycle_hours):
            h_full_hourly[cycle_hour - 1, :, :, :] = hourly_local_h[obs_idx]
        H_cycle_native = extract_native_jacobian_for_cycle(h_full_hourly, cycle_hours, config)
        source_path = HOURLY_NATIVE_RESPONSE_SOURCE_PATH

        # 5. Extract observations for this cycle
        y_cycle_hourly = extract_obs_for_cycle(y_full, cycle_hours, config)
        y_cycle = y_cycle_hourly
        if config.get('subtract_inactive_background', False):
            x_prior_native_background = build_cycle_prior_native(cycle_hours, config)
            y_cycle = adjust_obs_for_inactive_background(
                y_cycle,
                H_cycle_native,
                x_prior_native_background.flux,
                config,
            )
            print("  Subtracted inactive-region prior background from observations")

        if len(cycle_hours) == 0:
            raise ValueError("Hourly native response path requires non-empty cycle_hours")

        n_station = config.get('_n_station_from_jacobian')
        if n_station is None:
            n_station = H_cycle_native.shape[0] // len(cycle_hours)
        if n_station * len(cycle_hours) != H_cycle_native.shape[0]:
            raise ValueError(
                "Hourly native response path requires operator rows "
                "to factor into cycle hours x stations"
            )
        if y_cycle_hourly.size != H_cycle_native.shape[0]:
            raise ValueError(
                "Hourly native response path requires extracted observations to align "
                "with the hourly native operator rows"
            )

        observation_aggregation = build_cycle_observation_aggregation_matrix(
            obs_hours=cycle_hours,
            sub_daily_agg=config.get('sub_daily_agg', config.get('obs_agg', '3h')),
            n_stations=n_station,
            reduction='sum',
        )
        H_cycle = build_late_temporal_cycle_operator(
            hourly_native_operator=H_cycle_native,
            observation_aggregation=observation_aggregation,
            region_shape_operator=region_shape_operator,
        )
        y_cycle = observation_aggregation @ y_cycle_hourly
        print(f"  Hourly native response path enabled: H_cycle shape {H_cycle.shape}, y_cycle length {len(y_cycle)}")

        # 6. Build observation error covariance
        R_cycle_hourly = build_observation_error_covariance(len(y_cycle_hourly), config)
        R_cycle = observation_aggregation @ R_cycle_hourly @ observation_aggregation.T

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
            'bias_scalar_prior': config.get('bias_scalar_prior', 0.0),
            'bias_temporal_prior': config.get('bias_temporal_prior', 0.0),
            'bias_spatial_prior': config.get('bias_spatial_prior', 0.0),
            'bias_scalar_enabled': config.get('bias_scalar_enabled', False),
            'bias_scalar_unc': config.get('bias_scalar_unc', 0.5),
            'observation_operator_source_path': source_path,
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

        x_prior_flat = x_prior.to_flat()
        hourly_hx = H_cycle_native @ region_shape_operator @ x_prior_flat
        aggregated_hx = observation_aggregation @ hourly_hx
        result.late_temporal_diagnostics = {
            "source_path": source_path,
            "hourly_hx": np.asarray(hourly_hx, dtype=float),
            "aggregated_hx": np.asarray(aggregated_hx, dtype=float),
            "aggregated_y": np.asarray(y_cycle, dtype=float),
            "summary": summarize_late_temporal_diagnostics(
                hourly_hx=hourly_hx,
                aggregated_hx=aggregated_hx,
                aggregated_y=y_cycle,
            ),
        }

        # 10. Save cycle output
        save_cycle_output(result, cycle_idx, output_dir, config)

        # Store posterior flux for use as prior in next cycle
        # result.x_final is a StateVector with flux shape (n_time, n_grid)
        previous_posterior = {
            'flux': result.x_final.flux.copy(),  # Shape: (n_time_cycle, n_grid)
            'cycle_hours': cycle_hours,
            'time_coords': np.array(result.x_final.time_coords, copy=True),
        }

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
    prior_flux_path = config.get('prior_flux')
    true_flux_path = config.get('true_flux_path')
    output_prior_path = os.path.join(output_dir, 'prior_flux.nc')
    flux_scale = float(config.get('flux_scale', 1.0))
    common_attrs = {
        'jacobian_file': '' if config.get('jacobian_file') is None else str(config.get('jacobian_file')),
        'use_regional_aggregation': int(bool(config.get('use_regional_aggregation', False))),
        'window_length': -1 if config.get('window_length') is None else int(config.get('window_length')),
        'cycle_interval': -1 if config.get('cycle_interval') is None else int(config.get('cycle_interval')),
    }

    if prior_flux_path and os.path.exists(prior_flux_path):
        with xr.open_dataset(prior_flux_path) as source_prior_ds:
            prior_ds = source_prior_ds.load()
        if 'NEE' in prior_ds.data_vars:
            prior_ds['NEE'] = prior_ds['NEE'] * flux_scale
        if 'NEE_unc' in prior_ds.data_vars:
            prior_ds['NEE_unc'] = prior_ds['NEE_unc'] * flux_scale
        prior_ds.attrs['flux_scale'] = flux_scale
        prior_ds.attrs['source_role'] = 'assimilation_prior'
        prior_ds.attrs.update(common_attrs)
        prior_ds.to_netcdf(output_prior_path)
        print(f"...Saved prior_flux.nc: {output_prior_path}")

    if config.get('biosynthType', 'None') != 'None':
        if true_flux_path and os.path.exists(true_flux_path):
            output_true_path = os.path.join(output_dir, 'true_flux.nc')
            with xr.open_dataset(true_flux_path) as source_true_ds:
                true_ds = source_true_ds.load()
            true_ds.attrs['flux_scale'] = 1.0
            true_ds.attrs['source_role'] = 'true_flux'
            true_ds.attrs.update(common_attrs)
            true_ds.to_netcdf(output_true_path)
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

    # Replace NaN with 0 (regions with no footprint influence)
    # NaN values occur where STILT footprints don't reach - physically correct
    # but breaks numerical computation (H @ x returns NaN)
    n_nan = np.sum(np.isnan(H_full))
    if n_nan > 0:
        print(f"  Jacobian has {n_nan} NaN values ({100*n_nan/H_full.size:.1f}%), replacing with 0")
        H_full = np.nan_to_num(H_full, nan=0.0)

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


def extract_native_jacobian_for_cycle(H_full: np.ndarray, cycle_hours: List[int], config: Dict) -> np.ndarray:
    """
    Extract cycle Jacobian on the native Jacobian grid before runtime aggregation.
    """
    if H_full.ndim == 4:
        n_obs_time_full = H_full.shape[0]
        n_station = H_full.shape[1]
        n_time_offset_full = H_full.shape[2]
        n_grid_full = H_full.shape[3]

        state_times = get_cycle_state_times(cycle_hours, config)
        state_time_to_col = {state_time: idx for idx, state_time in enumerate(state_times)}
        timestep_hours = get_cycle_timestep_hours(config)
        backward_periods = int(config.get('backward_periods', len(state_times) * timestep_hours))

        obs_time_indices = [t - 1 for t in cycle_hours if t <= n_obs_time_full]
        if len(obs_time_indices) == 0:
            print(f"  WARNING: No valid obs_time indices for cycle {cycle_hours}")
            return np.zeros((0, len(state_times) * n_grid_full))

        lag_bins = get_cycle_window_length(config)
        n_time_offset = min(n_time_offset_full, lag_bins)
        n_obs_cycle = len(obs_time_indices) * n_station
        H_cycle = np.zeros((n_obs_cycle, len(state_times) * n_grid_full))

        row_idx = 0
        for obs_time_idx in obs_time_indices:
            obs_cycle_hour = obs_time_idx + 1
            obs_time = get_obs_time_for_cycle_hour(obs_cycle_hour, config)
            lag_start_time = obs_time - np.timedelta64(backward_periods, 'h')

            for station_idx in range(n_station):
                row = np.zeros((len(state_times), n_grid_full))
                for lag_idx in range(n_time_offset):
                    lag_time = lag_start_time + np.timedelta64(lag_idx * timestep_hours, 'h')
                    state_col = state_time_to_col.get(lag_time)
                    if state_col is None:
                        continue
                    row[state_col, :] = H_full[obs_time_idx, station_idx, lag_idx, :]
                H_cycle[row_idx, :] = row.reshape(-1)
                row_idx += 1

        print(f"  Extracted Jacobian for cycle: obs_times={obs_time_indices[0]+1}-{obs_time_indices[-1]+1}")
        print(
            f"  Jacobian shape: {H_cycle.shape} "
            f"(n_obs={n_obs_cycle}, n_time_offset={n_time_offset}, n_grid={n_grid_full})"
        )
        return H_cycle
    else:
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

        return np.hstack(H_slices)


def aggregate_jacobian_for_cycle(H_cycle_native: np.ndarray, config: Dict) -> np.ndarray:
    """
    Aggregate native-cycle Jacobian to the current state space if needed.
    """
    if not config.get('use_regional_aggregation', False):
        print(f"  Cycle Jacobian shape: {H_cycle_native.shape}")
        return H_cycle_native

    n_regions_config = config.get('n_regions', 67)
    n_grid_full = get_native_jacobian_grid_count(config)

    if n_grid_full == n_regions_config:
        print(f"  Jacobian already regional ({n_regions_config} regions), skipping aggregation")
        print(f"  Cycle Jacobian shape: {H_cycle_native.shape}")
        return H_cycle_native

    region_map = config.get('region_map', None)
    jacobian_aggregation_method = config.get('jacobian_aggregation_method', 'sum')

    from utils.regional_aggregation import aggregate_jacobian_columns
    H_cycle = aggregate_jacobian_columns(
        H_cycle_native, region_map, n_regions_config,
        n_time_steps=H_cycle_native.shape[1] // n_grid_full,
        aggregation_method=jacobian_aggregation_method
    )
    print(f"  Aggregated Jacobian shape: {H_cycle.shape}")
    print(f"  Cycle Jacobian shape: {H_cycle.shape}")
    return H_cycle


def extract_jacobian_for_cycle(H_full: np.ndarray, cycle_hours: List[int],
                                n_grid: int, config: Dict) -> np.ndarray:
    """
    Extract Jacobian subset for a specific cycle in the configured state space.
    """
    H_cycle_native = extract_native_jacobian_for_cycle(H_full, cycle_hours, config)
    return aggregate_jacobian_for_cycle(H_cycle_native, config)


def extract_obs_for_cycle(y_full: np.ndarray, cycle_hours: List[int],
                           config: Dict) -> np.ndarray:
    """
    Extract observation subset for a specific cycle.

    For cycling 4DEnVar, extract observations corresponding to the cycle's time window.

    Args:
        y_full: Full observation vector (n_obs_full,) or (n_obs_time, n_station)
        cycle_hours: Time steps for this cycle (1-based indices)
        config: Configuration dictionary

    Returns:
        y_cycle: Observation vector for this cycle (n_obs_cycle,)
    """
    # Convert cycle_hours to 0-based indices
    time_indices = [t - 1 for t in cycle_hours]

    # Determine shape of y_full
    if y_full.ndim == 1:
        # Flattened vector: need to know the original structure
        # Assume y_full = (obs_time * station).flatten()
        n_obs_full = len(y_full)
        n_station = config.get('_n_station_from_jacobian', config.get('n_stations', 2))
        n_obs_time_full = n_obs_full // n_station

        # Extract observations for each time step and station
        y_slices = []
        for t_idx in time_indices:
            if t_idx < n_obs_time_full:
                for s in range(n_station):
                    idx = t_idx * n_station + s
                    if idx < n_obs_full:
                        y_slices.append(y_full[idx])
        y_cycle = np.array(y_slices)
    elif y_full.ndim == 2:
        # 2D array: (obs_time, station) or (station, obs_time)
        # Determine which dimension is obs_time
        if y_full.shape[0] >= y_full.shape[1]:
            # Likely (obs_time, station)
            obs_time_indices = [t - 1 for t in cycle_hours if t <= y_full.shape[0]]
            y_cycle = y_full[np.ix_(obs_time_indices, range(y_full.shape[1]))].flatten()
        else:
            # Likely (station, obs_time)
            obs_time_indices = [t - 1 for t in cycle_hours if t <= y_full.shape[1]]
            y_cycle = y_full[np.ix_(range(y_full.shape[0]), obs_time_indices)].flatten()
    else:
        raise ValueError(f"Unexpected y_full shape: {y_full.shape}")

    print(f"  Extracted observations for cycle: {len(y_cycle)} values")
    return y_cycle


def adjust_obs_for_inactive_background(
    y_cycle: np.ndarray,
    h_cycle_native: np.ndarray,
    x_prior_native: np.ndarray,
    config: Dict,
) -> np.ndarray:
    """
    Subtract the inactive-subdomain prior contribution from observations.

    This is used when assimilating only an active subset of native regions while
    treating the excluded native regions as fixed background.
    """
    if not config.get('subtract_inactive_background', False):
        return y_cycle

    active_native_regions = config.get('native_region_ids', [])
    if not active_native_regions:
        return y_cycle

    n_native_regions = x_prior_native.shape[1]
    inactive_native_regions = sorted(set(range(n_native_regions)) - set(int(r) for r in active_native_regions))
    if not inactive_native_regions:
        return y_cycle

    n_state_bins = x_prior_native.shape[0]
    inactive_cols = []
    for t in range(n_state_bins):
        inactive_cols.extend([t * n_native_regions + region_id for region_id in inactive_native_regions])

    background = h_cycle_native[:, inactive_cols] @ x_prior_native[:, inactive_native_regions].reshape(-1)
    return y_cycle - background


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


def get_cycle_timestep_hours(config: Dict) -> int:
    """
    Get the cycle time-step length in hours from configuration.

    The cycling code operates on aggregated flux/observation steps rather than
    raw hourly indices. Most configs use `sub_daily_agg: '3h'`, but some runs
    use hourly windows.
    """
    step = str(config.get('sub_daily_agg', config.get('obs_agg', '3h'))).strip().lower()

    if step.endswith('h'):
        step = step[:-1]

    try:
        hours = int(float(step))
    except ValueError:
        hours = 3

    return max(1, hours)


def build_late_temporal_cycle_operator(
    hourly_native_operator: np.ndarray,
    observation_aggregation: np.ndarray,
    region_shape_operator: np.ndarray,
) -> np.ndarray:
    """
    Build the effective cycle operator A H_hourly E on the current cycle window.
    """
    hourly_native_operator = np.asarray(hourly_native_operator, dtype=float)
    observation_aggregation = np.asarray(observation_aggregation, dtype=float)
    region_shape_operator = np.asarray(region_shape_operator, dtype=float)

    if hourly_native_operator.ndim == 4:
        n_hourly_obs, n_stations, n_lag, n_native = hourly_native_operator.shape
        native_flat = hourly_native_operator.reshape(n_hourly_obs * n_stations, n_lag * n_native)
    elif hourly_native_operator.ndim == 3:
        n_hourly_obs, n_stations, n_native = hourly_native_operator.shape
        native_flat = hourly_native_operator.reshape(n_hourly_obs * n_stations, n_native)
    elif hourly_native_operator.ndim == 2:
        native_flat = hourly_native_operator
    else:
        raise ValueError(
            "Expected hourly_native_operator with 2, 3, or 4 dimensions, "
            f"got shape {hourly_native_operator.shape}"
        )

    projected = native_flat @ region_shape_operator
    return observation_aggregation @ projected


def expand_regional_state_to_raw_flux(
    regional_state: np.ndarray,
    region_shape_operator: np.ndarray,
    aggregation_method: str = "sum",
) -> np.ndarray:
    """
    Expand a regional state back to the native grid using the experimental S.
    """
    regional_state = np.asarray(regional_state, dtype=float)
    region_shape_operator = np.asarray(region_shape_operator, dtype=float)

    if regional_state.ndim == 1:
        regional_state = regional_state.reshape(1, -1)

    if aggregation_method == "sum":
        raw_flux = regional_state.dot(region_shape_operator.T)
    elif aggregation_method == "mean":
        raw_flux = np.zeros((regional_state.shape[0], region_shape_operator.shape[0]), dtype=float)
        for region_idx in range(region_shape_operator.shape[1]):
            members = np.where(region_shape_operator[:, region_idx] > 0.0)[0]
            if members.size == 0:
                continue
            raw_flux[:, members] = regional_state[:, region_idx][:, None]
    else:
        raise ValueError(f"Unknown aggregation_method: {aggregation_method}")

    if raw_flux.shape[0] == 1:
        return raw_flux[0]
    return raw_flux


def build_region_shape_operator_for_cycle(cycle_hours: List[int], config: Dict) -> np.ndarray:
    """
    Build the raw-grid expansion operator S for the current cycle.
    """
    x_prior_native = build_cycle_prior_native(cycle_hours, config)
    region_map = config.get('region_map', None)
    if region_map is None:
        raise ValueError("Raw observation operator path requires region_map in config")
    region_defs = convert_region_map_to_shape_operator_regions(region_map)
    n_time_bins, n_native_grid = x_prior_native.flux.shape
    n_regions = len(region_defs["regions"])
    shape_operator = np.zeros((n_time_bins * n_native_grid, n_time_bins * n_regions), dtype=float)

    for time_idx in range(n_time_bins):
        shape_operator_t = build_region_shape_operator(
            x_prior_native.flux[time_idx:time_idx + 1, :],
            region_defs,
        )
        row_start = time_idx * n_native_grid
        row_end = row_start + n_native_grid
        col_start = time_idx * n_regions
        col_end = col_start + n_regions
        shape_operator[row_start:row_end, col_start:col_end] = shape_operator_t

    return shape_operator


def build_native_state_flux_for_cycle(
    x_prior: StateVector,
    cycle_hours: List[int],
    config: Dict,
    region_shape_operator: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Expand the current cycle state onto the native Jacobian grid.

    This keeps the current 3-hour state definition unchanged while exposing the
    native-grid flux needed by the hourly-native-response source path.
    """
    native_grid = get_native_jacobian_grid_count(config)
    if x_prior.flux.shape[1] == native_grid:
        return np.asarray(x_prior.flux, dtype=float)

    if region_shape_operator is None:
        region_shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)

    native_flat = expand_regional_state_to_raw_flux(
        regional_state=x_prior.to_flat(),
        region_shape_operator=region_shape_operator,
        aggregation_method=resolve_flux_aggregation_method(config),
    )
    return np.asarray(native_flat, dtype=float).reshape(x_prior.flux.shape[0], native_grid)


def summarize_late_temporal_diagnostics(hourly_hx, aggregated_hx, aggregated_y=None):
    """
    Summarize the late temporal aggregation diagnostics for one cycle.
    """
    hourly_hx = np.asarray(hourly_hx, dtype=float)
    aggregated_hx = np.asarray(aggregated_hx, dtype=float)

    summary = {
        "n_hourly_values": int(hourly_hx.size),
        "n_aggregated_values": int(aggregated_hx.size),
        "rmse": float(np.sqrt(np.mean(np.square(aggregated_hx.reshape(-1))))) if aggregated_hx.size else 0.0,
    }
    if aggregated_y is not None:
        aggregated_y = np.asarray(aggregated_y, dtype=float).reshape(-1)
        if aggregated_y.shape == aggregated_hx.reshape(-1).shape:
            summary["innovation_rmse"] = float(
                np.sqrt(np.mean(np.square(aggregated_y - aggregated_hx.reshape(-1))))
            )
    return summary


def build_cycle_prior_from_posterior(cycle_hours: List[int], previous_posterior: Dict,
                                      config: Dict) -> StateVector:
    """
    Build prior state for a cycle using posterior from the previous cycle.

    In cycling 4DEnVar, the posterior from the previous cycle becomes the prior
    for the next cycle. This function extracts the appropriate time window from
    the stored posterior flux.

    Args:
        cycle_hours: Time steps for this cycle
        previous_posterior: Dictionary containing:
            - 'flux': Posterior flux from previous cycle (n_time_prev, n_grid)
            - 'cycle_hours': Cycle hours from previous cycle
        config: Configuration dictionary

    Returns:
        x_prior: Prior state vector (initialized from previous posterior)
    """
    from fourdenvar.core.state_vector import StateVector

    prev_flux = previous_posterior['flux']  # Shape: (n_time_prev, n_grid)
    prev_cycle_hours = previous_posterior.get('cycle_hours', [])
    prev_time_coords = previous_posterior.get('time_coords')

    x_prior = build_cycle_prior(cycle_hours, config)
    flux_cycle = x_prior.flux.copy()

    if prev_time_coords is None:
        prev_time_coords = get_cycle_state_times(prev_cycle_hours, config)
    prev_time_coords = np.asarray(prev_time_coords).astype('datetime64[ns]')
    current_time_coords = np.asarray(x_prior.time_coords).astype('datetime64[ns]')

    prev_time_to_idx = {time_coord: idx for idx, time_coord in enumerate(prev_time_coords)}
    overlap_count = 0
    for curr_idx, time_coord in enumerate(current_time_coords):
        prev_idx = prev_time_to_idx.get(time_coord)
        if prev_idx is None or prev_idx >= prev_flux.shape[0]:
            continue
        flux_cycle[curr_idx, :] = prev_flux[prev_idx, :]
        overlap_count += 1

    updated_prior = StateVector(
        flux=flux_cycle,
        time_coords=x_prior.time_coords,
        grid_coords=x_prior.grid_coords,
    )

    print(
        f"  Prior built from previous cycle posterior: shape={flux_cycle.shape}, "
        f"overlap_bins={overlap_count}/{len(current_time_coords)}"
    )

    return updated_prior


def build_cycle_prior(cycle_hours: List[int], config: Dict) -> StateVector:
    """
    Build prior state for a specific cycle in the configured state space.
    """
    x_prior_native = build_cycle_prior_native(cycle_hours, config)

    if not config.get('use_regional_aggregation', False):
        return x_prior_native

    n_regions = config.get('n_regions', x_prior_native.flux.shape[1])
    if x_prior_native.flux.shape[1] == n_regions:
        return x_prior_native

    region_map = config.get('region_map', None)
    region_areas = config.get('region_areas', None)
    flux_aggregation_method = resolve_flux_aggregation_method(config)

    flux_data = aggregate_flux_to_regions(
        x_prior_native.flux, region_map, n_regions, region_areas, flux_aggregation_method
    )

    grid_coords = build_region_centroid_grid_coords(config, flux_data.shape[1])
    return StateVector(
        flux=flux_data,
        time_coords=x_prior_native.time_coords,
        grid_coords=grid_coords,
    )


def build_region_centroid_grid_coords(config: Dict, n_regions: int) -> np.ndarray:
    """
    Build physical region centroid coordinates for regional state vectors.

    B_spatial_corr_len and localization_cutoff are specified in km, so regional
    coordinates must be physical lat/lon centroids rather than region IDs.
    """
    region_map = config.get('region_map', None)
    if region_map is None:
        return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)

    grid_file = config.get('grid_file', None)
    input_dir = config.get('input_dir', 'input_dir')
    if grid_file is None:
        return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)
    grid_path = grid_file if os.path.isabs(str(grid_file)) else os.path.join(input_dir, 'grid', str(grid_file))
    if not os.path.exists(grid_path):
        return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)

    try:
        with xr.open_dataset(grid_path) as grid_ds:
            if 'lat' not in grid_ds.coords or 'lon' not in grid_ds.coords or 'regidx' not in grid_ds:
                return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)
            lat2d, lon2d = np.meshgrid(grid_ds['lat'].values, grid_ds['lon'].values, indexing='ij')
            regidx = np.asarray(grid_ds['regidx'].values)
            land = np.asarray(grid_ds['land'].values) == 1 if 'land' in grid_ds else np.isfinite(regidx)
            coords = []
            for region_id in sorted(region_map.keys()):
                members = np.asarray(region_map[region_id], dtype=int)
                mask = np.isin(regidx, members) & land
                if not np.any(mask):
                    coords.append((float(region_id), 0.0))
                else:
                    coords.append((float(np.nanmean(lat2d[mask])), float(np.nanmean(lon2d[mask]))))
    except Exception as exc:
        print(f"  Warning: failed to build physical region centroids from {grid_path}: {exc}")
        return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)

    if len(coords) != n_regions:
        return np.array([(i, 0.0) for i in range(n_regions)], dtype=object)
    return np.array(coords, dtype=object)


def build_cycle_prior_native(cycle_hours: List[int], config: Dict) -> StateVector:
    """
    Build prior state for a specific cycle on the native Jacobian grid.
    """
    # Load prior flux
    prior_flux_path = config.get('prior_flux')
    prior_flux = xr.open_dataset(prior_flux_path)

    state_times = get_cycle_state_times(cycle_hours, config)
    timestep_hours = get_cycle_timestep_hours(config)

    # Extract flux data
    if 'NEE' in prior_flux.data_vars:
        flux_full = prior_flux['NEE'].values
    else:
        flux_full = list(prior_flux.data_vars.values())[0].values

    # Handle different flux dimensions
    if flux_full.ndim == 3:
        # (time, lat, lon) - need to handle grid mapping
        # Load grid to get land mask - use configured prior_flux_grid_file
        input_dir = config.get('input_dir', 'input_dir')
        grid_file = config.get('prior_flux_grid_file', config.get('grid_file', 'grid.nc'))
        grid_path = os.path.join(input_dir, 'grid', grid_file)

        # Check if we need to regrid from prior flux lat/lon to jacobian grid
        # This is needed when prior flux grid (Biome_CenW: 81x128) differs from
        # target grid (grid3: 171x198 with 67 regions)
        jacobian_grid_file = config.get('jacobian_file', None)
        use_regional = config.get('use_regional_aggregation', False)
        native_jacobian_grids = get_native_jacobian_grid_count(config)

        if (jacobian_grid_file and use_regional and
            os.path.exists(grid_path) and flux_full.shape[1:] != (171, 198)):
            # Grids are incompatible - need to regrid using lat/lon interpolation
            orig_shape = flux_full.shape  # (time, lat, lon)
            # Load source (prior flux) and target (jacobian) grids
            flux_full = regrid_flux_to_jacobian_grid(
                flux_full, flux_full.shape[1] * flux_full.shape[2], native_jacobian_grids, config
            )
            n_grid_total = native_jacobian_grids
            # flux_full is now (time, n_regions)
            print(f"  ... regridded flux from {orig_shape} to {flux_full.shape} via lat/lon interpolation")
            # Keep regional aggregation enabled. Regridding lands us on the native
            # Jacobian grid; custom region_map may still merge those native columns.
            skip_regional_agg = False
        elif os.path.exists(grid_path):
            # Grids are compatible - use original reshape logic
            skip_regional_agg = False
            grid_ds = xr.open_dataset(grid_path)
            land = grid_ds['land'].values if 'land' in grid_ds else None
            grididx = grid_ds['grididx'].values if 'grididx' in grid_ds else None

            if land is not None and grididx is not None:
                # Get land grid indices
                land_mask = (land == 1)
                land_grididx = np.unique(grididx[land_mask])

                # Reshape flux: extract land grids only
                n_lat, n_lon = flux_full.shape[1], flux_full.shape[2]
                flux_land = np.zeros((flux_full.shape[0], len(land_grididx)))

                for i, gid in enumerate(land_grididx):
                    lat_idx, lon_idx = np.where(grididx == gid)
                    if len(lat_idx) > 0:
                        flux_land[:, i] = flux_full[:, lat_idx[0], lon_idx[0]]

                flux_full = flux_land
                print(f"  ...reshaped flux from (time, lat, lon) to (time, {len(land_grididx)} grid)")
            else:
                # No land mask, flatten all grids
                flux_full = flux_full.reshape(flux_full.shape[0], -1)
                n_grid_total = flux_full.shape[1]
        else:
            # No grid file, flatten
            skip_regional_agg = False
            flux_full = flux_full.reshape(flux_full.shape[0], -1)
            n_grid_total = flux_full.shape[1]
    else:
        skip_regional_agg = False

    # Now flux_full should be (time, n_grid)
    n_grid_total = flux_full.shape[1]

    # Check if we need to regrid from prior flux grid to jacobian grid
    # (this is a second check in case flux was already (time, n_grid) format)
    jacobian_grid_file = config.get('jacobian_file', None)
    if jacobian_grid_file and config.get('use_regional_aggregation', False):
        native_jacobian_grids = get_native_jacobian_grid_count(config)
        if n_grid_total != native_jacobian_grids:
            # Need to regrid flux onto the native Jacobian grid first. Any additional
            # state-space reduction (e.g. 67 -> 26 regions) happens via region_map below.
            # Use nearest neighbor or area-weighted regridding
            flux_full = regrid_flux_to_jacobian_grid(
                flux_full, n_grid_total, native_jacobian_grids, config
            )
            print(
                f"  ... regridded flux from {n_grid_total} grids "
                f"to {native_jacobian_grids} native jacobian grids"
            )
            n_grid_total = native_jacobian_grids
            skip_regional_agg = False

    flux_full_cycle = aggregate_flux_to_cycle_state_times(
        flux_full[:, :min(flux_full.shape[1], n_grid_total)],
        prior_flux['time'].values,
        state_times,
        timestep_hours,
    )
    flux_data = flux_full_cycle

    # Apply flux scale
    flux_scale = config.get('flux_scale', 0.5)
    flux_data = flux_data * flux_scale

    time_coords = state_times

    # Create grid coordinates
    n_grid_actual = flux_data.shape[1]
    grid_coords = np.array([(i, 0) for i in range(n_grid_actual)], dtype=object)

    return StateVector(
        flux=flux_data,
        time_coords=time_coords,
        grid_coords=grid_coords
    )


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


def _build_temporal_correlation_matrix(time_coords: np.ndarray, corr_len_hours: float) -> np.ndarray:
    """Build state-time correlation matrix on aggregated time bins."""
    if corr_len_hours is None or corr_len_hours <= 0:
        return np.eye(len(time_coords))

    time_hours = np.array([t.astype('datetime64[h]').astype(int) for t in time_coords], dtype=float)
    dt = np.abs(time_hours[:, None] - time_hours[None, :])
    return np.exp(-(dt / float(corr_len_hours)))


def _build_spatial_correlation_matrix(grid_coords: np.ndarray, corr_len_km: float) -> np.ndarray:
    """Build region-space correlation matrix using current state-space centroids."""
    if corr_len_km is None or corr_len_km <= 0:
        return np.eye(len(grid_coords))

    coords = np.array([[float(lat), float(lon)] for lat, lon in grid_coords], dtype=float)
    dist_km = 6371.0 * haversine_distances(np.radians(coords))
    return np.exp(-(dist_km / float(corr_len_km)))


def _build_correlated_background_covariance(
    x_prior: StateVector,
    variance_scale: float,
    spatial_corr_len_km: float,
    temporal_corr_len_hours: float,
) -> np.ndarray:
    """Build separable B = sigma^2 * kron(C_t, C_s) on the current state space."""
    c_t = _build_temporal_correlation_matrix(x_prior.time_coords, temporal_corr_len_hours)
    c_s = _build_spatial_correlation_matrix(x_prior.grid_coords, spatial_corr_len_km)
    corr = np.kron(c_t, c_s)
    np.fill_diagonal(corr, 1.0)
    return corr * variance_scale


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

    if config.get('B_spatial_corr', False):
        spatial_corr_len_km = config.get('B_spatial_corr_len', config.get('spatial_corr_len', None))
        temporal_corr_len_hours = config.get('B_temporal_corr_len', config.get('temporal_corr_len', None))
        B_static = _build_correlated_background_covariance(
            x_prior,
            variance_scale=B_scale_static,
            spatial_corr_len_km=spatial_corr_len_km,
            temporal_corr_len_hours=temporal_corr_len_hours,
        )
        B_flow = _build_correlated_background_covariance(
            x_prior,
            variance_scale=B_scale_flow,
            spatial_corr_len_km=spatial_corr_len_km,
            temporal_corr_len_hours=temporal_corr_len_hours,
        )
    else:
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

    late_temporal = getattr(result, 'late_temporal_diagnostics', None)
    if late_temporal:
        if "source_path" in late_temporal:
            diag_vars['late_temporal_source_path'] = np.str_(late_temporal['source_path'])
        diag_vars['late_temporal_hourly_hx'] = (
            ['hourly_observation'],
            np.asarray(late_temporal['hourly_hx'], dtype=float),
        )
        diag_vars['late_temporal_aggregated_hx'] = (
            ['observation'],
            np.asarray(late_temporal['aggregated_hx'], dtype=float),
        )
        diag_vars['late_temporal_aggregated_y'] = (
            ['observation'],
            np.asarray(late_temporal['aggregated_y'], dtype=float),
        )
        for key, value in late_temporal.get('summary', {}).items():
            diag_vars[f'late_temporal_{key}'] = value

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

    combined_ds = _stitch_cycle_posteriors_by_time(all_posteriors)

    # Check if using regional aggregation
    use_regional = config.get('use_regional_aggregation', False)

    if use_regional:
        # Distribute regional posterior back to grid scale
        print(f"  Distributing regional posterior to grid scale...")

        # Load region map and prior flux for weights
        flux_redistribution_method = resolve_flux_redistribution_method(config)
        _, redistribution_map, _ = get_regional_redistribution_config(config)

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
            combined_ds['NEE'].values, redistribution_map, n_grid_total,
            prior_flux_grid, time_indices, aggregation_method=flux_redistribution_method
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
        # Save combined product
        combined_ds.to_netcdf(output_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})

        # Also save as post_flux_combined.nc for post_process compatibility
        dir_name = os.path.dirname(output_path)
        post_flux_path = os.path.join(dir_name, 'post_flux_combined.nc')
        combined_ds.to_netcdf(post_flux_path, encoding={'NEE': {'zlib': True, 'complevel': 9}})

        print(f"  Saved combined product: {output_path}")
        print(f"  Saved post_flux_combined.nc: {post_flux_path}")


def _stitch_cycle_posteriors_by_time(all_posteriors: List[xr.Dataset]) -> xr.Dataset:
    """
    Stitch overlapping cycle posterior products onto a unique time axis.

    Later cycles receive higher weight when multiple posterior estimates exist
    for the same timestamp.
    """
    if len(all_posteriors) == 0:
        raise ValueError("No cycle posteriors supplied for stitching")

    template = all_posteriors[0]
    data_var_names = list(template.data_vars)
    if len(data_var_names) != 1:
        raise ValueError("Expected exactly one posterior data variable for stitching")

    data_var = data_var_names[0]
    if 'time' not in template[data_var].dims:
        raise ValueError("Posterior dataset must contain a time dimension")

    time_chunks = []
    value_chunks = []
    weight_chunks = []
    for cycle_idx, ds in enumerate(all_posteriors, start=1):
        time_chunks.append(np.asarray(ds['time'].values))
        value_chunks.append(np.asarray(ds[data_var].values, dtype=float))
        weight_chunks.append(np.full(ds.sizes['time'], float(cycle_idx), dtype=float))

    all_times = np.concatenate(time_chunks)
    all_values = np.concatenate(value_chunks, axis=0)
    all_weights = np.concatenate(weight_chunks)

    unique_times = np.unique(all_times)
    stitched_values = np.zeros((len(unique_times),) + all_values.shape[1:], dtype=float)

    for time_idx, timestamp in enumerate(unique_times):
        mask = all_times == timestamp
        weights = all_weights[mask]
        values = all_values[mask]
        weighted = values * weights[:, None]
        stitched_values[time_idx] = np.sum(weighted, axis=0) / np.sum(weights)

    coords = {'time': unique_times}
    for coord_name in template.coords:
        if coord_name == 'time':
            continue
        coords[coord_name] = template.coords[coord_name].values

    stitched = xr.Dataset(
        {
            data_var: (
                template[data_var].dims,
                stitched_values,
            )
        },
        coords=coords,
        attrs=dict(template.attrs),
    )
    stitched[data_var].attrs = dict(template[data_var].attrs)
    return stitched
