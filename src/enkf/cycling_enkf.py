"""
Cycling EnSRF driver for sliding window assimilation.

This module implements a sliding window cycling Ensemble Square Root Filter
(EnSRF) for atmospheric carbon flux inversion. The cycling approach:
- Uses a 24-hour assimilation window
- Advances by 6 hours each cycle
- Creates 18-hour overlap between consecutive cycles
- Propagates posterior information from one cycle to the next
"""

import numpy as np
import xarray as xr
import os
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from enkf.ensemble import generate_prior_ensemble_correlated, make_positive_definite
from enkf.localization import haversine_distance
from utils.regional_aggregation import (
    get_regional_aggregation_config,
    aggregate_flux_to_regions,
    expand_regions_to_grid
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
    window_length = config.get('window_length', 8)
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

    Cycle 1: time steps 1-8
    Cycle 2: time steps 3-10
    Cycle n: time steps (2n-1) to min(2n+7, n_time_steps)

    Args:
        cycle_idx: Cycle index (1-based)
        config: Configuration dictionary
        n_time_steps: Total time steps in the month

    Returns:
        cycle_hours: List of time steps for this cycle
    """
    window_length = config.get('window_length', 8)
    cycle_interval = config.get('cycle_interval', 2)

    start_step = (cycle_idx - 1) * cycle_interval + 1
    end_step = min(start_step + window_length - 1, n_time_steps)

    return list(range(start_step, end_step + 1))


def get_n_time_steps(config):
    """
    Get the number of time steps from the prior_flux file.

    Args:
        config: Configuration dictionary

    Returns:
        n_time_steps: Number of time steps in the prior_flux
    """
    prior_path = os.path.join(config['output_dir'],
                              f"{config['name']}/prior_flux.nc")
    if os.path.exists(prior_path):
        prior = xr.open_dataset(prior_path)
        return len(prior['time'])
    return 248  # Default for 3-hourly August


def get_month_hours(year, month):
    """
    Get the number of hours in a month.

    Args:
        year: Year
        month: Month

    Returns:
        n_hours: Number of hours in the month
    """
    # Get last day of month
    last_day = pd.Timestamp(year, month, 1) + MonthEnd(0)
    n_days = last_day.day

    return n_days * 24


def cycling_ensrf(year, month, config):
    """
    Main cycling EnSRF driver: execute sliding window cycling EnSRF.

    Args:
        year: Year
        month: Month
        config: Configuration dictionary
    """
    import gc as gc_module

    print('#~~~~~~~~~~~~~~~ Running Cycling EnSRF ~~~~~~~~~~~~~~~#')

    # 1. Compute number of cycles and window boundaries
    n_time_steps = get_n_time_steps(config)
    n_cycles = compute_n_cycles(config, n_time_steps)

    # Check for regional aggregation
    use_regional = config.get('use_regional_aggregation', False)
    n_grid_original = config.get('n_grid', 824)  # Original grid count

    if use_regional:
        print(f"\n...Loading regional aggregation configuration...")
        n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        n_grid = n_regions  # State dimension is number of regions
        config['n_grid'] = n_regions
        config['region_map'] = region_map
        config['region_areas'] = region_areas
        config['use_regional_aggregation'] = True
        print(f"  State dimension: {n_regions} regions × {config.get('window_length', 8)}h = {n_regions * config.get('window_length', 8)} variables")
    else:
        n_grid = n_grid_original

    print(f"...Cycling configuration:")
    print(f"      window_length: {config.get('window_length', 8)} time steps")
    print(f"      cycle_interval: {config.get('cycle_interval', 2)} time steps")
    print(f"      n_cycles: {n_cycles}")
    print(f"      n_time_steps: {n_time_steps}")
    print(f"      n_grid: {n_grid} {'regions' if use_regional else 'grids'}")

    prev_posterior = None  # Previous cycle posterior (None for Cycle 1)
    prev_cycle_hours = None  # Previous cycle hour range

    all_cycle_posts = []  # Save all cycle posteriors for combination

    for cycle_idx in range(1, n_cycles + 1):
        print(f"...Running Cycle {cycle_idx}/{n_cycles}...")

        # 2. Compute current window time step range
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        print(f"      Cycle {cycle_idx} time steps: {cycle_hours[0]}-{cycle_hours[-1]} "
              f"({len(cycle_hours)} time steps)")

        # 3. Build prior ensemble (overlap uses previous posterior)
        prior_ensemble = build_cycle_prior(
            cycle_hours, prev_cycle_hours, prev_posterior, config
        )

        # 4. Get window observations
        obs_window = get_cycle_observations(cycle_hours, config)

        # 5. Run single-window EnSRF analysis
        posterior_ensemble = run_window_ensrf(
            prior_ensemble, obs_window, config
        )

        # 6. Save cycle output (expanded to grid for storage)
        save_cycle_output(posterior_ensemble, cycle_idx, config)

        # 7. Record for combination (use expanded ensemble for consistency with saved data)
        # Note: posterior_ensemble is still in regional form here, which is what we need
        # for the next cycle's blending. Only expand for final output.
        all_cycle_posts.append({
            'cycle': cycle_idx,
            'hours': cycle_hours,
            'ensemble': posterior_ensemble  # Regional form for cycling
        })

        # 8. Propagate to next cycle (use regional form for blending)
        prev_posterior = posterior_ensemble  # Regional form
        prev_cycle_hours = cycle_hours

        print(f"      Cycle {cycle_idx} complete.")

        # Explicit cleanup after each cycle to prevent file handle accumulation
        # Keep prev_posterior and prev_cycle_hours for next cycle blending
        gc_module.collect()

    # 9. Combine all cycle results into monthly product
    print('...Combining cycle products...')
    combined = combine_cycle_products(all_cycle_posts, config)
    save_combined_product(combined, config)

    # 10. Save cycling diagnostics
    save_cycling_diagnostics(all_cycle_posts, config)

    print('...Cycling EnSRF complete.')


def build_cycle_prior(cycle_hours, prev_cycle_hours, prev_posterior, config):
    """
    Build cycling prior ensemble.

    - Overlap region: use previous cycle posterior
    - New region: use SiB4 original prior

    Args:
        cycle_hours: Current cycle hour range
        prev_cycle_hours: Previous cycle hour range
        prev_posterior: Previous cycle posterior ensemble
        config: Configuration dictionary

    Returns:
        prior_ensemble: xarray Dataset with NEE_ensemble (time, grid, member)
    """
    # Load original SiB4 prior
    prior_flux = load_prior_flux(config)  # (time, grid)
    prior_unc = load_prior_unc(config)    # (time, grid)

    n_grid = config.get('n_grid', 824)
    use_regional = config.get('use_regional_aggregation', False)

    # Regional aggregation: aggregate prior flux to regions
    if use_regional:
        region_map = config.get('region_map', None)
        region_areas = config.get('region_areas', None)
        n_regions = config.get('n_regions', 9)
        flux_aggregation_method = config.get('flux_aggregation_method', 'mean')

        # Check if prior flux is already regional (from construct_flux_vec)
        n_grid_prior = prior_flux.sizes.get('grid', 0)

        if n_grid_prior == n_regions:
            # Already regional, just extract data
            print(f"...prior flux already regional ({n_regions} regions)")
            prior_flux_region = prior_flux['NEE'].data
            prior_unc_region = prior_unc.data
        else:
            # Need to aggregate from full grid
            print(f"...aggregating prior flux from {n_grid_prior} grids to {n_regions} regions")
            prior_flux_grid = prior_flux['NEE'].data
            prior_unc_grid = prior_unc.data

            prior_flux_region = aggregate_flux_to_regions(
                prior_flux_grid, region_map, n_regions, region_areas, flux_aggregation_method
            )
            prior_unc_region = aggregate_flux_to_regions(
                prior_unc_grid, region_map, n_regions, region_areas, flux_aggregation_method
            )

        # Create regional datasets
        prior_flux = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], prior_flux_region)},
            coords={
                'time': prior_flux['time'].data if 'time' in prior_flux.dims else prior_flux.coords['time'].data,
                'grid': np.arange(n_regions)
            }
        )
        # Handle prior_unc which could be DataArray or already have regional data
        if hasattr(prior_unc, 'coords') and 'time' in prior_unc.coords:
            prior_unc = xr.Dataset(
                data_vars={'NEE_unc': (['time', 'grid'], prior_unc_region)},
                coords={
                    'time': prior_unc.coords['time'].data if hasattr(prior_unc.coords['time'].data, '__len__') else prior_flux['time'].data,
                    'grid': np.arange(n_regions)
                }
            )
        print(f"...regional aggregation: prior flux aggregated to {n_regions} regions")

    # Check if we have previous posterior to blend with
    if prev_posterior is not None and prev_cycle_hours is not None:
        # Compute overlap mask
        overlap_mask, prior_mean, prior_sd = blend_prior_posterior(
            cycle_hours, prev_cycle_hours, prev_posterior,
            prior_flux, prior_unc, n_grid, config
        )
    else:
        # Cycle 1: all from SiB4
        # Extract flux and uncertainty for cycle hours
        prior_mean = extract_flux_for_hours(prior_flux, cycle_hours)
        # prior_unc has 'NEE_unc' variable, not 'NEE'
        if hasattr(prior_unc, 'data_vars') and 'NEE_unc' in prior_unc.data_vars:
            prior_sd = extract_flux_for_hours(prior_unc.rename({'NEE_unc': 'NEE'}), cycle_hours)
        else:
            prior_sd = extract_flux_for_hours(prior_unc, cycle_hours)

    # Generate ensemble members
    n_members = config.get('n_members', 100)
    seed = config.get('ensemble_seed', 42)
    np.random.seed(seed)

    # Flux scale factor for sensitivity tests (applied to prior mean only)
    flux_scale = config.get('flux_scale', 1.0)

    # Scale prior uncertainty to better match true error
    # Analysis shows prior_unc underestimates true error by ~50%
    # Use a scale factor to increase ensemble spread
    ens_spread_scale = config.get('ens_spread_scale', 2.0)

    # Flatten for ensemble generation
    prior_mean_flat = prior_mean.flatten()
    prior_sd_flat = prior_sd.flatten()

    # Apply flux scale to prior mean (for sensitivity tests)
    prior_mean_flat = prior_mean_flat * flux_scale

    # Generate spatially correlated perturbations
    # Use correlation matrix to generate realistic ensemble spread
    spatial_corr_len = config.get('spatial_corr_len', 50)  # km
    use_correlated_ens = config.get('use_correlated_ensemble', True)

    # Reshape to (time, grid, member)
    n_time = len(cycle_hours)

    if use_correlated_ens:
        # Generate correlated ensemble perturbations

        # Build spatial correlation matrix (for one time step)
        # Grid coordinates - use region centroids if in regional mode
        use_regional = config.get('use_regional_aggregation', False)

        if use_regional:
            # Use region centroids for spatial correlation
            from utils.regional_aggregation import get_region_centroids
            region_map = config.get('region_map', None)
            centroids = get_region_centroids(config, region_map)
            grid_lats = np.array([c[0] for c in centroids])
            grid_lons = np.array([c[1] for c in centroids])
            print(f"...using region centroids for spatial correlation ({n_grid} regions)")
        else:
            # Use full grid coordinates
            grid_path = config.get('input_dir', '') + "grid/grid.nc"
            if os.path.exists(grid_path):
                grid_ds = xr.open_dataset(grid_path).load()
                if 'mean_lat' in grid_ds and 'mean_lon' in grid_ds:
                    grid_lats = grid_ds['mean_lat'].data[:n_grid]
                    grid_lons = grid_ds['mean_lon'].data[:n_grid]
                else:
                    # Fallback to uniform grid
                    grid_lats = np.linspace(-47, -34, n_grid)
                    grid_lons = np.linspace(166, 179, n_grid)
            else:
                # Fallback coordinates
                grid_lats = np.linspace(-47, -34, n_grid)
                grid_lons = np.linspace(166, 179, n_grid)

        # Compute spatial correlation matrix using exponential decay
        # Use vectorized haversine distance computation
        grid_coords = np.column_stack([grid_lats, grid_lons])  # (n_grid, 2)
        dist_matrix = np.zeros((n_grid, n_grid))
        for i in range(n_grid):
            dist_matrix[i, :] = haversine_distance(
                grid_coords[i, 0], grid_coords[i, 1],
                grid_coords[:, 0], grid_coords[:, 1]
            )
        corr_matrix = np.exp(-dist_matrix / spatial_corr_len)

        # Ensure positive definiteness
        corr_matrix = make_positive_definite(corr_matrix)

        # Generate ensemble for each time step with correlated perturbations
        ensemble_flat = np.zeros((prior_mean_flat.size, n_members))

        for t_idx in range(n_time):
            time_base = t_idx * n_grid
            # Generate correlated perturbations for this time step
            time_unc = prior_sd_flat[time_base:time_base + n_grid] * ens_spread_scale

            # Use Cholesky decomposition to generate correlated perturbations
            L = np.linalg.cholesky(corr_matrix)
            uncorr = np.random.normal(0, 1, (n_grid, n_members))
            corr_perturb = L @ uncorr

            ensemble_flat[time_base:time_base + n_grid, :] = \
                prior_mean_flat[time_base:time_base + n_grid, np.newaxis] + \
                time_unc[:, np.newaxis] * corr_perturb
    else:
        # Generate ensemble: mean + std * N(0,1)
        # Scale up uncertainty to better represent true error
        ensemble_flat = prior_mean_flat[:, np.newaxis] + \
                        (prior_sd_flat * ens_spread_scale)[:, np.newaxis] * \
                        np.random.randn(prior_mean_flat.size, n_members)

    # Reshape to (time, grid, member)
    ensemble_3d = ensemble_flat.reshape(n_time, n_grid, n_members)

    # Create xarray dataset
    return ensemble_to_xarray(ensemble_3d, cycle_hours, config)


def blend_prior_posterior(cycle_hours, prev_cycle_hours, prev_posterior,
                          prior_flux, prior_unc, n_grid, config):
    """
    Blend previous posterior with original prior for overlapping region.

    Args:
        cycle_hours: Current cycle hours
        prev_cycle_hours: Previous cycle hours
        prev_posterior: Previous posterior ensemble
        prior_flux: Original prior flux (time, grid)
        prior_unc: Original prior uncertainty (time, grid)
        n_grid: Number of grid points
        config: Configuration dictionary

    Returns:
        overlap_mask: Boolean mask for overlap region (n_time,)
        prior_mean: Blended prior mean (n_time, n_grid)
        prior_sd: Blended prior std (n_time, n_grid)
    """
    # Get overlap blend alpha from config
    alpha = config.get('overlap_blend_alpha', 0.7)
    use_blend = config.get('overlap_blend', True)

    # Initialize arrays
    n_time = len(cycle_hours)
    prior_mean = np.zeros((n_time, n_grid))
    prior_sd = np.zeros((n_time, n_grid))
    overlap_mask = np.zeros(n_time, dtype=bool)

    # Extract previous posterior mean and std
    prev_post_mean = np.mean(prev_posterior['NEE_ensemble'], axis=-1).data
    prev_post_std = np.std(prev_posterior['NEE_ensemble'], axis=-1, ddof=1).data

    # Build mapping from cycle hours to previous cycle hours
    prev_hour_to_idx = {h: i for i, h in enumerate(prev_cycle_hours)}

    for i, hour in enumerate(cycle_hours):
        if hour in prev_hour_to_idx:
            # This hour is in overlap region - use previous posterior
            overlap_mask[i] = True
            prev_idx = prev_hour_to_idx[hour]

            if use_blend:
                # Blend: alpha * posterior + (1-alpha) * prior
                prior_mean[i] = alpha * prev_post_mean[prev_idx] + \
                               (1 - alpha) * extract_flux_for_hours(prior_flux, [hour]).flatten()
                # prior_unc has 'NEE_unc' variable, not 'NEE'
                if hasattr(prior_unc, 'data_vars') and 'NEE_unc' in prior_unc.data_vars:
                    prior_sd[i] = alpha * prev_post_std[prev_idx] + \
                                 (1 - alpha) * extract_flux_for_hours(prior_unc.rename({'NEE_unc': 'NEE'}), [hour]).flatten()
                else:
                    prior_sd[i] = alpha * prev_post_std[prev_idx] + \
                                 (1 - alpha) * extract_flux_for_hours(prior_unc, [hour]).flatten()
            else:
                # Pure posterior (no blend)
                prior_mean[i] = prev_post_mean[prev_idx]
                prior_sd[i] = prev_post_std[prev_idx]
        else:
            # This hour is in new region - use original prior
            prior_mean[i] = extract_flux_for_hours(prior_flux, [hour]).flatten()
            # prior_unc has 'NEE_unc' variable, not 'NEE'
            if hasattr(prior_unc, 'data_vars') and 'NEE_unc' in prior_unc.data_vars:
                prior_sd[i] = extract_flux_for_hours(prior_unc.rename({'NEE_unc': 'NEE'}), [hour]).flatten()
            else:
                prior_sd[i] = extract_flux_for_hours(prior_unc, [hour]).flatten()

    return overlap_mask, prior_mean, prior_sd


def extract_flux_for_hours(flux_dataset, hours):
    """
    Extract flux data for specific hours.

    Args:
        flux_dataset: xarray Dataset with NEE (time, grid) or DataArray with (time, grid)
        hours: List of hour indices (1-based)

    Returns:
        extracted: numpy array (n_hours, n_grid)
    """
    # Convert 1-based hour indices to 0-based time indices
    time_indices = [h - 1 for h in hours if h - 1 < len(flux_dataset['time'])]

    # Handle both Dataset and DataArray inputs
    if hasattr(flux_dataset, 'data_vars'):
        # Dataset with NEE variable
        return flux_dataset['NEE'].isel(time=time_indices).data
    else:
        # DataArray directly
        return flux_dataset.isel(time=time_indices).data


def load_prior_flux(config):
    """Load original SiB4 prior flux."""
    prior_path = os.path.join(config['output_dir'],
                              f"{config['name']}/prior_flux.nc")
    with xr.open_dataset(prior_path) as ds:
        return ds.load()


def load_prior_unc(config):
    """Load original SiB4 prior uncertainty."""
    prior_path = os.path.join(config['output_dir'],
                              f"{config['name']}/prior_flux.nc")
    with xr.open_dataset(prior_path) as ds:
        loaded = ds.load()
    return loaded['NEE_unc']


def get_cycle_observations(cycle_hours, config):
    """
    Get observations for a specific cycle window.

    For cycling EnKF with 4D Jacobian (obs_time, station, time, grid):
    - cycle_hours defines the flux optimization window (e.g., [1,2,3,4,5,6])
    - Observations at hour h are sensitive to flux at hours [h-5, h] (for 6-hour offset)
    - So we select observations where [h-5, h] overlaps with cycle_hours

    Args:
        cycle_hours: List of hour indices for this cycle (1-based, e.g., [1, 2, ..., 24])
        config: Configuration dictionary

    Returns:
        obs_window: xarray Dataset with observations for this window
    """
    import gc as gc_module

    # Load full observations
    obs_path = os.path.join(config['output_dir'],
                            f"{config['name']}/observations.nc")
    with xr.open_dataset(obs_path) as obs_full:
        obs_full_loaded = obs_full.load()

    # Get the actual number of observations in the file
    n_obs_available = len(obs_full_loaded['obs_time'])

    # Load Jacobian from input_dir (original 4D format)
    # The saved jacobian in output_dir may be aggregated, so we need the original
    input_dir = config.get('input_dir', '')
    jac_path = os.path.join(input_dir, 'jacobian', 'jacobian_2023_08.nc')

    if os.path.exists(jac_path):
        with xr.open_dataset(jac_path) as jac_full:
            jac_full_loaded = jac_full.load()

        # Get Jacobian dimensions
        n_obs_time_full = jac_full_loaded.sizes.get('obs_time', 744)
        n_flux_offset = jac_full_loaded.sizes.get('time', 6)  # flux time offsets (0-5)

        # cycle_hours is the flux optimization window (e.g., [1,2,3,4,5,6])
        flux_start = min(cycle_hours)
        flux_end = max(cycle_hours)

        # Observation at hour h is affected by flux at hours [h-5, h] (for 6-hour offset)
        # So we need obs where [h-n_flux_offset+1, h] overlaps with [flux_start, flux_end]
        obs_start = flux_start  # Earliest observation that constrains flux_start
        obs_end = min(flux_end + n_flux_offset - 1, n_obs_time_full)  # Latest observation

        # Get obs_time indices within window (0-based, converting from 1-based cycle_hours)
        # IMPORTANT: Also bound by the actual observations available
        obs_indices = [i for i in range(min(n_obs_time_full, n_obs_available))
                       if obs_start <= (i + 1) <= obs_end]

        if len(obs_indices) == 0:
            # Fallback: use direct index mapping
            obs_indices = [h - 1 for h in cycle_hours if 0 <= h - 1 < n_obs_available]
            print(f"      Warning: No observations in window, using fallback: {obs_indices}")

        result = obs_full_loaded.isel(obs_time=obs_indices)
        jac_full_loaded.close()
    else:
        # Fallback: use saved Jacobian from output_dir
        jac_path = os.path.join(config['output_dir'],
                                f"{config['name']}/jacobian.nc")
        with xr.open_dataset(jac_path) as jac_full:
            jac_full_loaded = jac_full.load()

        time_indices = [h - 1 for h in cycle_hours if h - 1 < len(jac_full_loaded['time'])]
        obs_indices = [i for i in range(len(jac_full_loaded['obs_time']))
                       if i < len(jac_full_loaded['time']) and (jac_full_loaded['time'].isel(time=i).data - 1) in cycle_hours]

        if len(obs_indices) == 0:
            obs_indices = [h - 1 for h in cycle_hours if 0 <= h - 1 < n_obs_available]

        result = obs_full_loaded.isel(obs_time=obs_indices)
        jac_full_loaded.close()

    # Explicit cleanup
    del obs_full_loaded
    gc_module.collect()

    return result


def run_window_ensrf(prior_ensemble, observations, config):
    """
    Run single-window EnSRF analysis.

    This function delegates to bayesinv_enkf.py for the actual analysis.

    Args:
        prior_ensemble: xarray Dataset with NEE_ensemble (time, grid, member)
        observations: xarray Dataset with observations for this window
        config: Configuration dictionary

    Returns:
        posterior_ensemble: Posterior ensemble dataset with updated ensemble
    """
    import gc as gc_module
    # Lazy import to avoid circular dependency
    from bayesinv_enkf import run_etkf_analysis

    # Load Jacobian from input_dir (original 4D format)
    # The saved jacobian in output_dir may be aggregated
    input_dir = config.get('input_dir', '')
    jac_path = os.path.join(input_dir, 'jacobian', 'jacobian_2023_08.nc')

    if not os.path.exists(jac_path):
        # Fallback to output_dir Jacobian
        jac_path = os.path.join(config['output_dir'],
                                 f"{config['name']}/jacobian.nc")

    jacobian_full = xr.open_dataset(jac_path).load()

    # Get cycle hours from prior_ensemble time coordinate
    cycle_hours = prior_ensemble['hour'].values.tolist()
    n_time_window = len(cycle_hours)

    # For 4D Jacobian (obs_time, station, time, grid), we need to build
    # the observation operator H that maps state (n_time_window * n_grid) to obs space
    # H will have shape (n_obs, n_time_window * n_grid)

    # Get Jacobian dimensions
    n_obs_time_full = jacobian_full.sizes.get('obs_time', 744)
    n_station_full = jacobian_full.sizes.get('station', 2)
    n_flux_offset = jacobian_full.sizes.get('time', 6)  # flux time offsets (0-5)
    n_grid_full = jacobian_full.sizes.get('grid', 824)

    # Determine which observations constrain the flux window
    flux_start = min(cycle_hours)
    flux_end = max(cycle_hours)
    obs_start = flux_start
    obs_end = min(flux_end + n_flux_offset - 1, n_obs_time_full)

    # Get obs_time indices within window
    all_obs_time_indices = [i for i in range(n_obs_time_full)
                            if obs_start <= (i + 1) <= obs_end]

    # Filter by obs_hours configuration
    obs_hours_config = config.get('obs_hours', list(range(24)))
    obs_agg = config.get('obs_agg', '3h')
    agg_hours = int(obs_agg.replace('h', '')) if 'h' in str(obs_agg) else 3

    filtered_obs_time_indices = []
    for i in all_obs_time_indices:
        hour_of_day = i % 24
        if hour_of_day in obs_hours_config and (hour_of_day % agg_hours) == 0:
            filtered_obs_time_indices.append(i)

    print(f"    Jacobian: flux window={flux_start}-{flux_end}, "
          f"obs window={obs_start}-{obs_end}, "
          f"filtered obs: {len(filtered_obs_time_indices)}")

    if len(filtered_obs_time_indices) == 0:
        raise ValueError(f"No valid observations in window {flux_start}-{flux_end}")

    # Build H matrix: for each observation, map flux offsets to cycle_hours
    # H[obs_idx, sta, offset, grid] where offset k -> flux at hour (obs_hour - k)
    # We need flux at cycle_hours, so for each t_idx with flux_hour = cycle_hours[t_idx]:
    #   offset = obs_hour - flux_hour
    H_rows = []
    for obs_idx in filtered_obs_time_indices:
        obs_hour = obs_idx + 1  # 1-based
        H_row = np.zeros((n_station_full, n_time_window, n_grid_full))

        for sta in range(n_station_full):
            for t_idx, flux_hour in enumerate(cycle_hours):
                offset = obs_hour - flux_hour
                if 0 <= offset < n_flux_offset:
                    # H has shape (obs_time, station, time, grid)
                    H_row[sta, t_idx, :] = jacobian_full['H'].isel(
                        obs_time=obs_idx, station=sta, time=offset).values

        H_rows.append(H_row)

    H_stack = np.stack(H_rows, axis=0)  # (n_obs_raw, 2, n_time_window, n_grid_full)

    # Time aggregation (merge consecutive hourly obs into 3h obs)
    n_obs_raw = H_stack.shape[0]
    agg_groups = []
    group_start = 0
    while group_start < n_obs_raw:
        group_end = min(group_start + agg_hours, n_obs_raw)
        agg_groups.append((group_start, group_end))
        group_start = group_end

    H_aggregated = []
    for group_start, group_end in agg_groups:
        H_group = H_stack[group_start:group_end, :, :, :]
        H_mean = np.mean(H_group, axis=0)  # (2, n_time_window, n_grid_full)
        H_aggregated.append(H_mean)

    H_agg = np.stack(H_aggregated, axis=0)  # (n_groups, 2, n_time_window, n_grid_full)

    # Merge (aggregated_obs_time, station) dimensions
    n_groups = H_agg.shape[0]
    n_station = H_agg.shape[1]
    n_obs_agg = n_groups * n_station

    H_reshaped = H_agg.reshape(n_obs_agg, n_time_window, H_agg.shape[3])  # (n_obs_agg, n_time_window, n_grid_full)

    # Regional aggregation: aggregate grids to regions
    use_regional = config.get('use_regional_aggregation', False)
    if use_regional:
        n_regions = config.get('n_grid', 9)
        region_map = config.get('region_map', None)
        jacobian_aggregation_method = config.get('jacobian_aggregation_method', 'sum')

        print(f"    Aggregating Jacobian to {n_regions} regions...")

        # Aggregate Jacobian columns by region
        H_region = np.zeros((H_reshaped.shape[0], n_time_window, n_regions))

        sorted_region_ids = sorted(region_map.keys())
        for i, reg_id in enumerate(sorted_region_ids):
            jac_indices = region_map[reg_id]
            if len(jac_indices) > 0:
                H_region[:, :, i] = np.mean(H_reshaped[:, :, jac_indices], axis=2)

        H_final = H_region
        print(f"    Jacobian aggregated: {n_grid_full} grids -> {n_regions} regions")
    else:
        H_final = H_reshaped

    # Reshape to 2D matrix (n_obs, n_time * n_grid)
    n_grid = H_final.shape[2]
    H_2d = H_final.reshape(n_obs_agg, n_time_window * n_grid)

    # Save obs_time values for later use (before cleanup)
    obs_time_values = jacobian_full['obs_time'].values.copy()
    obs_time_values_flat = obs_time_values.astype('datetime64[ns]')

    # Build observation coordinates to match the H matrix
    # Each row of H corresponds to (station, obs_time) pair
    obs_times_used = []
    stations_used = []

    for group_idx, (group_start, group_end) in enumerate(agg_groups):
        for sta in range(n_station_full):
            # Get the representative obs_time for this aggregated group
            # Use the first obs_time in the group
            rep_obs_idx = filtered_obs_time_indices[group_start]
            rep_obs_time = obs_time_values[rep_obs_idx]
            obs_times_used.append(rep_obs_time)
            stations_used.append(f'STA_{sta}')

    # Create regional Jacobian dataset with proper coordinates
    jacobian = xr.Dataset(
        data_vars={'H': (['y', 'x'], H_2d)},
        coords={
            'y': np.arange(n_obs_agg),
            'x': np.arange(n_time_window * n_grid),
            'obs_time': ('y', obs_times_used),
            'station': ('y', stations_used),
            'time': prior_ensemble['time'].data[:n_time_window],
            'grid': np.arange(n_grid)
        }
    )
    print(f"    Jacobian shape: {jacobian.sizes}")

    # Explicit cleanup
    del jacobian_full, H_stack, H_agg, H_reshaped
    gc_module.collect()

    # Create observation dataset that matches the Jacobian structure
    # Load full observations
    obs_full_path = os.path.join(config['output_dir'],
                                 f"{config['name']}/observations.nc")
    obs_full = xr.open_dataset(obs_full_path).load()

    # Build observations matching the Jacobian rows
    # Each Jacobian row corresponds to (station, aggregated_obs_time)
    n_obs_agg = len(agg_groups) * n_station_full
    obs_dat_X = np.zeros(n_obs_agg)
    obs_sd = np.zeros(n_obs_agg)

    obs_station_list = []
    obs_time_list = []

    # Pre-process observations for faster lookup
    obs_by_station = {}
    for sta_name in obs_full['station'].values:
        obs_by_station[str(sta_name)] = obs_full.sel(station=sta_name)

    for group_idx, (group_start, group_end) in enumerate(agg_groups):
        group_obs_indices = filtered_obs_time_indices[group_start:group_end]

        for sta in range(n_station_full):
            # Get station name from config
            sta_name = config['stations'][sta] if sta < len(config['stations']) else f'STA_{sta}'

            # Get observations for this station in this group
            group_vals = []
            if sta_name in obs_by_station:
                obs_sta = obs_by_station[sta_name]
                for obs_idx in group_obs_indices:
                    obs_time_val = obs_time_values_flat[obs_idx]
                    # Find nearest obs_time
                    if 'obs_time' in obs_sta.dims:
                        time_diffs = np.abs(obs_sta['obs_time'].values - obs_time_val)
                        nearest_idx = np.argmin(time_diffs)
                        obs_val = obs_sta['dat_X'].isel(obs_time=nearest_idx).values
                        if not np.isnan(obs_val):
                            group_vals.append(obs_val)

            if group_vals:
                obs_dat_X[group_idx * n_station_full + sta] = np.mean(group_vals)
                obs_sd[group_idx * n_station_full + sta] = 0.1
            else:
                obs_dat_X[group_idx * n_station_full + sta] = np.nan
                obs_sd[group_idx * n_station_full + sta] = 0.1

            obs_station_list.append(sta_name)
            obs_time_list.append(obs_time_values_flat[filtered_obs_time_indices[group_start]])

    # Create observation dataset
    obs_window = xr.Dataset(
        data_vars={
            'dat_X': ('y', obs_dat_X),
            'sd': ('y', obs_sd)
        },
        coords={
            'y': np.arange(n_obs_agg),
            'station': ('y', obs_station_list),
            'obs_time': ('y', obs_time_list)
        }
    )

    del obs_full, obs_by_station
    gc_module.collect()

    # Load and subset observation error covariance
    obs_error_cov = None
    obs_error_cov_path = os.path.join(config['output_dir'],
                                      f"{config['name']}/observation_error_cov.nc")
    if os.path.exists(obs_error_cov_path):
        # Use diagonal R based on config obs_error_scale
        obs_error_cov = xr.Dataset(
            data_vars={'R': (['y_1', 'y_2'], np.eye(n_obs_agg) * 0.01)},
            coords={'y_1': np.arange(n_obs_agg),
                    'y_2': np.arange(n_obs_agg)}
        )

    # Run EnSRF analysis
    posterior = run_etkf_analysis(
        prior_ensemble, jacobian, obs_window, config, obs_error_cov
    )

    return posterior


def ensemble_to_xarray(ensemble_3d, cycle_hours, config):
    """
    Convert numpy ensemble array to xarray Dataset.

    Args:
        ensemble_3d: numpy array (time, grid, member)
        cycle_hours: List of hour indices (1-based)
        config: Configuration dictionary

    Returns:
        ensemble: xarray Dataset
    """
    n_time = ensemble_3d.shape[0]
    n_grid = ensemble_3d.shape[1]
    n_members = ensemble_3d.shape[2]

    # Load time coordinates from prior flux
    prior = load_prior_flux(config)
    time_coords = prior['time'].isel(time=[h-1 for h in cycle_hours if h-1 < len(prior['time'])])

    ds = xr.Dataset(
        data_vars=dict(
            NEE_ensemble=(['time', 'grid', 'member'], ensemble_3d)
        ),
        coords=dict(
            time=time_coords.data,
            year=('time', prior['year'].isel(time=[h-1 for h in cycle_hours if h-1 < len(prior['time'])]).data),
            t=('time', prior['t'].isel(time=[h-1 for h in cycle_hours if h-1 < len(prior['time'])]).data),
            hour=('time', np.array(cycle_hours)),
            grid=prior['grid'].data[:n_grid] if len(prior['grid']) >= n_grid else prior['grid'].data,
            member=np.arange(1, n_members + 1)
        )
    )

    # Add ensemble statistics
    ensemble_mean = np.mean(ensemble_3d, axis=2)
    ensemble_spread = np.std(ensemble_3d, axis=2, ddof=1)

    ds = ds.assign(
        NEE_mean=(['time', 'grid'], ensemble_mean),
        NEE_spread=(['time', 'grid'], ensemble_spread)
    )

    return ds


def expand_ensemble_if_regional(posterior_ensemble, config):
    """
    Expand regional ensemble to grid scale if using regional aggregation.

    Args:
        posterior_ensemble: xarray Dataset with NEE_ensemble
        config: Configuration dictionary

    Returns:
        posterior_ensemble_expanded: xarray Dataset (expanded to grid if regional)
    """
    use_regional = config.get('use_regional_aggregation', False)
    if not use_regional:
        return posterior_ensemble

    n_grid_original = 824  # Full grid count
    n_regions = config.get('n_grid', 9)
    region_map = config.get('region_map', None)

    # Expand each ensemble member from regions to grid
    NEE_ensemble_regional = posterior_ensemble['NEE_ensemble'].data  # (time, regions, members)
    n_time = NEE_ensemble_regional.shape[0]
    n_members = NEE_ensemble_regional.shape[2]

    NEE_ensemble_expanded = np.zeros((n_time, n_grid_original, n_members))

    for m in range(n_members):
        # Process all time steps at once for this member
        NEE_member = NEE_ensemble_regional[:, :, m]  # (time, regions)
        NEE_ensemble_expanded[:, :, m] = expand_regions_to_grid(
            NEE_member, region_map, n_grid_original
        )

    # Create expanded dataset
    posterior_ensemble_expanded = xr.Dataset(
        data_vars={'NEE_ensemble': (['time', 'grid', 'member'], NEE_ensemble_expanded)},
        coords={
            'time': posterior_ensemble['time'].data,
            'grid': np.arange(n_grid_original),
            'member': posterior_ensemble['member'].data
        }
    )
    print(f"      Expanded from {n_regions} regions to {n_grid_original} grids")
    return posterior_ensemble_expanded


def save_cycle_output(posterior_ensemble, cycle_idx, config):
    """
    Save posterior ensemble for a cycle.

    Args:
        posterior_ensemble: xarray Dataset
        cycle_idx: Cycle index (1-based)
        config: Configuration dictionary
    """
    from util_funcs import save

    # Create cycle-specific dataset name
    save_name = f'post_ensemble_cycle_{cycle_idx:02d}'
    save(posterior_ensemble, save_name, config)
    print(f"      Saved {save_name}")


def combine_cycle_products(cycle_posts, config):
    """
    Combine all cycle posteriors into monthly product.

    Overlap regions use weighted average:
    - Hours covered by single cycle: use that cycle's posterior directly
    - Hours covered by multiple cycles: weighted average (weight = position in window)

    Args:
        cycle_posts: List of dicts with 'cycle', 'hours', 'ensemble'
        config: Configuration dictionary

    Returns:
        combined: xarray Dataset with combined monthly product
    """
    # Get month dimensions
    n_time = get_n_time_steps(config)
    n_grid = config.get('n_grid', 824)

    # Initialize accumulators
    combined_mean = np.zeros((n_time, n_grid))
    combined_weight = np.zeros((n_time, n_grid))

    for cycle_data in cycle_posts:
        hours = cycle_data['hours']
        # Get ensemble data as numpy array and compute mean
        ensemble_data = cycle_data['ensemble']['NEE_ensemble'].data
        post_mean = np.mean(ensemble_data, axis=-1)  # (n_time_cycle, n_grid)

        # Accumulate to monthly array
        for i, h in enumerate(hours):
            if h <= n_time:
                # Weight: later positions in window get higher weight
                # (they represent more "updated" information)
                weight = (i + 1) / len(hours)
                combined_mean[h-1] += weight * post_mean[i]
                combined_weight[h-1] += weight

    # Normalize
    combined_mean /= combined_weight

    # Create xarray dataset
    return combined_array_to_xarray(combined_mean, config)


def combined_array_to_xarray(combined_mean, config):
    """
    Convert combined numpy array to xarray Dataset.

    Args:
        combined_mean: numpy array (n_hours, n_grid)
        config: Configuration dictionary

    Returns:
        combined: xarray Dataset
    """
    # Load time coordinates from prior flux
    prior = load_prior_flux(config)

    ds = xr.Dataset(
        data_vars=dict(
            NEE=(['time', 'grid'], combined_mean)
        ),
        coords=dict(
            time=prior['time'].data,
            year=('time', prior['year'].data),
            t=('time', prior['t'].data),
            hour=('time', prior['hour'].data),
            grid=prior['grid'].data
        )
    )

    return ds


def save_combined_product(combined, config):
    """
    Save combined monthly product.

    Args:
        combined: xarray Dataset
        config: Configuration dictionary
    """
    from util_funcs import save

    save(combined, 'post_flux_combined', config)
    print('...Saved post_flux_combined')


def save_cycling_diagnostics(cycle_posts, config):
    """
    Save cycling diagnostics.

    Args:
        cycle_posts: List of dicts with cycle data
        config: Configuration dictionary
    """
    # Collect diagnostics per cycle
    diagnostics = {
        'cycle_number': [],
        'n_hours': [],
        'posterior_mean': [],
        'posterior_spread': []
    }

    for cycle_data in cycle_posts:
        diagnostics['cycle_number'].append(cycle_data['cycle'])
        diagnostics['n_hours'].append(len(cycle_data['hours']))

        # Compute ensemble statistics
        ensemble = cycle_data['ensemble']
        post_mean = np.mean(ensemble['NEE_ensemble'], axis=-1)
        post_std = np.std(ensemble['NEE_ensemble'], axis=-1, ddof=1)

        diagnostics['posterior_mean'].append(float(np.mean(post_mean.data)))
        diagnostics['posterior_spread'].append(float(np.mean(post_std.data)))

    # Convert to xarray Dataset
    diag_ds = xr.Dataset(
        data_vars={
            k: (['cycle'], v) for k, v in diagnostics.items()
        },
        coords=dict(
            cycle=('cycle', diagnostics['cycle_number'])
        )
    )

    from util_funcs import save
    save(diag_ds, 'cycling_diagnostics', config)
    print('...Saved cycling_diagnostics')
