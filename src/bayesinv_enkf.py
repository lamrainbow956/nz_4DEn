#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Run Ensemble Kalman Filter inversion.
#
# ETKF-based analysis update with localization and inflation.
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import xarray as xr
import os

# Import custom modules
from util_funcs import save, concentration_to_mole_fraction, mole_fraction_to_concentration, unit_check_summary
from enkf.etkf import etkf_analysis, ensrf_analysis
from enkf.localization import apply_localization, create_localization_matrix
from enkf.inflation import multiplicative_inflation
from enkf.diagnostics import ensemble_spread, rmse, spread_skill_ratio
# -----------------------------------------------------------------------------


def ensemble_to_state_matrix(ensemble):
    """
    Convert ensemble xarray.Dataset to state matrix for EnKF.

    Args:
        ensemble: Dataset with NEE_ensemble (time, grid, member)

    Returns:
        X: State matrix (n_state, n_members)
    """
    # Stack time and grid into single state dimension
    # xarray stack puts new dim at end, so we get (member, time*grid)
    # We need to transpose to (time*grid, member)
    stacked = ensemble['NEE_ensemble'].stack(x=('time', 'grid'))
    X = stacked.data.T  # Transpose from (member, n_state) to (n_state, n_member)
    return X


def state_matrix_to_ensemble(X, template_ds):
    """
    Convert state matrix back to xarray.Dataset.

    Args:
        X: State matrix (n_state, n_members) or (n_state,) for mean
        template_ds: Template dataset with time/grid coordinates

    Returns:
        Dataset with NEE_ensemble (time, grid, member)
    """
    n_state = X.shape[0]

    # Unstack state dimension back to time, grid
    if len(X.shape) == 1:
        # Single column (mean)
        data_3d = X.reshape(len(template_ds['time']), len(template_ds['grid']))
        ds = xr.Dataset(
            data_vars=dict(NEE=(['time', 'grid'], data_3d)),
            coords={
                'time': template_ds['time'],
                'grid': template_ds['grid'],
                'year': ('time', template_ds['year'].data),
                't': ('time', template_ds['t'].data),
                'hour': ('time', template_ds['hour'].data)
            }
        )
    else:
        # Multiple members
        n_members = X.shape[1]
        data_3d = X.reshape(len(template_ds['time']), len(template_ds['grid']), n_members)
        ds = xr.Dataset(
            data_vars=dict(NEE_ensemble=(['time', 'grid', 'member'], data_3d)),
            coords={
                'time': template_ds['time'],
                'grid': template_ds['grid'],
                'member': np.arange(1, n_members + 1),
                'year': ('time', template_ds['year'].data),
                't': ('time', template_ds['t'].data),
                'hour': ('time', template_ds['hour'].data)
            }
        )
    return ds


def quality_control_observations(y, H, X_prior, R_diag, config):
    """
    Quality control observations by rejecting outliers with innovations > threshold * sigma.

    The innovation is computed as: innovation = y - H @ x_prior_mean
    Observations with |innovation| > qc_threshold * sqrt(R) are rejected.

    Args:
        y: Observation vector (n_obs,)
        H: Observation operator matrix (n_obs, n_state)
        X_prior: Prior ensemble (n_state, n_members)
        R_diag: Observation error variance diagonal (n_obs,)
        config: Configuration dictionary with qc_threshold (default: 2.0)

    Returns:
        qc_mask: Boolean mask for observations to KEEP (True = keep, False = reject)
        n_rejected: Number of rejected observations
        rejection_info: Dictionary with rejection details
    """
    qc_threshold = config.get('qc_threshold', 2.0)  # Default 2 sigma

    # Compute prior ensemble mean
    x_prior_mean = np.mean(X_prior, axis=1)

    # Compute prior equivalent in observation space: H @ x_prior_mean
    y_prior = H @ x_prior_mean

    # Compute innovations: y - H @ x_prior
    innovations = y - y_prior

    # Compute observation error standard deviation
    obs_std = np.sqrt(R_diag)

    # Normalized innovations (innovation / sigma)
    normalized_innovations = innovations / obs_std

    # QC mask: keep observations with |normalized innovation| <= threshold
    qc_mask = np.abs(normalized_innovations) <= qc_threshold

    # Count rejections
    n_rejected = np.sum(~qc_mask)

    # Build rejection info
    rejection_info = {
        'n_total': len(y),
        'n_kept': np.sum(qc_mask),
        'n_rejected': n_rejected,
        'qc_threshold': qc_threshold,
        'innovation_range': [float(innovations.min()), float(innovations.max())],
        'normalized_innovation_range': [float(normalized_innovations.min()),
                                         float(normalized_innovations.max())]
    }

    # Log rejected observations
    if n_rejected > 0:
        rejected_idx = np.where(~qc_mask)[0]
        print(f"    QC rejected {n_rejected}/{len(y)} observations (|innovation| > {qc_threshold}*sigma)")
        # Print details for rejected obs (limit to first 10)
        for idx in rejected_idx[:10]:
            print(f"      Obs {idx}: innovation={innovations[idx]:.3f} ppm, "
                  f"normalized={normalized_innovations[idx]:.2f}, "
                  f"threshold={qc_threshold * obs_std[idx]:.3f} ppm")
        if n_rejected > 10:
            print(f"      ... and {n_rejected - 10} more")

    return qc_mask, n_rejected, rejection_info


def construct_observation_operator(jacobian, ensemble, obs_dataset, obs_error_cov=None):
    """
    Construct observation operator H for EnKF.

    The observation operator maps from state space to observation space.
    For linear H, this is simply the Jacobian matrix.

    Args:
        jacobian: Jacobian dataset with H (y, x) where x=(time,grid)
        ensemble: Prior ensemble dataset
        obs_dataset: Observations dataset
        obs_error_cov: Observation error covariance dataset (optional)

    Returns:
        H: Observation operator matrix (n_obs, n_state)
        y: Observation vector (n_obs,)
        R: Observation error covariance (n_obs, n_obs)
        R_diag: Observation error variance diagonal (n_obs,)
    """
    # Check if Jacobian has structured coordinates (station, obs_time) or flat y
    has_station_dim = 'station' in jacobian.dims
    has_obs_time_dim = 'obs_time' in jacobian.dims
    has_station_coord = 'station' in jacobian.coords and jacobian['station'].ndim > 1
    has_y_coords = 'station' in jacobian.coords and 'obs_time' in jacobian.coords and jacobian['station'].ndim == 1

    # Select only observed values (drop NaN)
    if 'station' in obs_dataset.dims and 'obs_time' in obs_dataset.dims:
        obs_stacked = obs_dataset.stack(y=('station', 'obs_time'))
    else:
        obs_stacked = obs_dataset
    valid_mask = ~np.isnan(obs_stacked['dat_X'].data)

    # Match Jacobian to observation times
    if has_y_coords:
        # Jacobian has flat y with station and obs_time as 1D coordinates
        # Match by comparing coordinates
        jac_station = jacobian['station'].values
        jac_obs_time = jacobian['obs_time'].values

        if 'station' in obs_stacked.dims and 'obs_time' in obs_stacked.dims:
            obs_y_values = obs_stacked.stack(y=('station', 'obs_time'))['y'].values
            obs_station_values = obs_stacked.stack(y=('station', 'obs_time'))['station'].values
            obs_time_values = obs_stacked.stack(y=('station', 'obs_time'))['obs_time'].values
        else:
            obs_station_values = obs_stacked['station'].values if 'station' in obs_stacked.coords else None
            obs_time_values = obs_stacked['obs_time'].values if 'obs_time' in obs_stacked.coords else None
            obs_y_values = np.arange(len(obs_stacked['y'])) if 'y' in obs_stacked.dims else np.arange(len(valid_mask))

        # Find matching indices
        matching_indices = []
        valid_indices = np.where(valid_mask)[0]
        for idx in valid_indices:
            if obs_station_values is not None and obs_time_values is not None:
                obs_sta = obs_station_values[idx]
                obs_tim = obs_time_values[idx]
                # Find matching Jacobian index
                for jac_idx in range(len(jac_station)):
                    if str(jac_station[jac_idx]) == str(obs_sta) and np.datetime64(jac_obs_time[jac_idx]) == np.datetime64(obs_tim):
                        matching_indices.append(jac_idx)
                        break
        H = jacobian['H'].isel(y=matching_indices).data if matching_indices else jacobian['H'].data
        y = obs_stacked['dat_X'].data[valid_mask]

    elif has_station_dim and has_obs_time_dim:
        # Structured Jacobian - stack it
        jacobian_stacked = jacobian.stack(y=('station', 'obs_time')).stack(x=('time', 'grid'))

        obs_y_values = obs_stacked['y'].values[valid_mask]
        jac_y_values = jacobian_stacked['y'].values

        # Find matching indices
        matching_indices = []
        for obs_y in obs_y_values:
            for jac_idx, jac_y in enumerate(jac_y_values):
                if jac_y[0] == obs_y[0] and np.datetime64(jac_y[1]) == np.datetime64(obs_y[1]):
                    matching_indices.append(jac_idx)
                    break
            else:
                station_mask = [j[0] == obs_y[0] for j in jac_y_values]
                station_indices = [i for i in range(len(jac_y_values)) if station_mask[i]]
                if station_indices:
                    time_diffs = [np.abs(np.datetime64(jac_y_values[i][1]) - np.datetime64(obs_y[1]))
                                 for i in station_indices]
                    best_local_idx = np.argmin(time_diffs)
                    matching_indices.append(station_indices[best_local_idx])

        H = jacobian_stacked['H'].isel(y=matching_indices).data if matching_indices else jacobian_stacked['H'].data
        y = obs_stacked['dat_X'].data[valid_mask]

    else:
        # Flat Jacobian (regional mode) - use directly
        jacobian_stacked = jacobian
        matching_indices = np.where(valid_mask)[0]
        H = jacobian_stacked['H'].isel(y=matching_indices).data
        y = obs_stacked['dat_X'].data[valid_mask]

    # Observation error variance (diagonal R)
    # First try to load from observation_error_cov.nc
    if obs_error_cov is not None and 'R' in obs_error_cov:
        # obs_error_cov is already subsetted to valid observations
        # so we don't need to apply valid_mask again
        R_diag_full = np.diag(obs_error_cov['R'].data)
        # Take only the first len(y) elements since obs_error_cov may have been
        # subsetted to exactly the valid observations
        R_diag = R_diag_full[:len(y)]
        print(f"    Loaded R from observation_error_cov: mean={np.mean(R_diag):.3e}, sqrt={np.sqrt(np.mean(R_diag)):.3f} ppm")
    elif 'R' in obs_dataset:
        R_diag = obs_stacked['R'].data[valid_mask]
    else:
        # Default: 0.5 ppm (matching construct_obs_error_cov default for OSSE)
        R_diag = np.ones(np.sum(valid_mask)) * 0.25  # 0.5^2 = 0.25

    R = np.diag(R_diag)

    return H, y, R, R_diag


def create_obs_localization_matrix(jacobian, grid_ds, obs_dataset, cutoff):
    """
    Create observation-space localization matrix.

    For each state variable (time, grid point) and observation, compute
    the Gaspari-Cohn localization weight based on their spatial distance.

    Args:
        jacobian: Jacobian dataset with station coordinates
        grid_ds: Grid dataset with lat/lon for each grid point
        obs_dataset: Observations dataset with station info
        cutoff: Localization cutoff distance in km

    Returns:
        L: Localization matrix (n_state, n_obs)
    """
    from enkf.localization import gaspari_cohn, haversine_distance

    # Get grid coordinates - use mean_lat/mean_lon which have per-grid-cell values
    if 'mean_lat' in grid_ds and 'mean_lon' in grid_ds:
        # Use the per-grid-cell coordinates (shape: 824,)
        grid_lats = grid_ds['mean_lat'].data
        grid_lons = grid_ds['mean_lon'].data
        n_grid = len(grid_lats)
    elif 'lat' in grid_ds and 'lon' in grid_ds:
        # Fallback: try to extract from 2D grid
        lat_1d = grid_ds['lat'].data
        lon_1d = grid_ds['lon'].data
        if 'grididx' in grid_ds:
            grididx = grid_ds['grididx'].data
            mask = ~np.isnan(grididx)
            lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
            grid_lats = lat_2d[mask].flatten()
            grid_lons = lon_2d[mask].flatten()
            n_grid = len(grid_lats)
        else:
            grid_lats = lat_1d.flatten()
            grid_lons = lon_1d.flatten()
            n_grid = len(grid_lats)
    else:
        # Last resort: use default coordinates
        print("    Warning: No lat/lon coordinates found, using defaults")
        grid_lats = np.zeros(824)
        grid_lons = np.zeros(824)
        n_grid = 824

    # Use the jacobian's time dimension, not the grid dataset's
    # The jacobian is already subsetted for the cycling window
    n_time = len(jacobian['time']) if 'time' in jacobian.dims else 248

    # Get observation locations
    obs_stacked = obs_dataset.stack(y=('station', 'obs_time'))
    valid_mask = ~np.isnan(obs_stacked['dat_X'].data)
    obs_y = obs_stacked['y'][valid_mask]

    # Get station coordinates from jacobian or use defaults
    station_coords = {}
    if 'station' in jacobian.dims:
        # Try to get from coords or attributes
        try:
            for station in jacobian['station'].data:
                station_key = str(station)
                # Check if there are station-specific coordinates
                # Use study region coordinates (Anhui province, China)
                # YC (Yucheng): southern part of study region
                # HXW (Huainan): northern part of study region
                station_coords[station_key] = {
                    'lat': 29.5 if 'YC' in station_key else 31.5,
                    'lon': 119.0 if 'YC' in station_key else 120.5
                }
        except:
            pass

    # If no station coords, use default locations
    if not station_coords:
        station_coords = {
            'YC': {'lat': 29.5, 'lon': 119.0},
            'HXW': {'lat': 31.5, 'lon': 120.5}
        }

    print(f"    Station coordinates: {station_coords}")
    print(f"    Grid points: {n_grid}, Time steps: {n_time}")
    print(f"    Observations: {len(obs_y)}")
    print(f"    Localization cutoff: {cutoff} km")

    # Build localization matrix
    # Shape: (n_state, n_obs) where n_state = n_time * n_grid
    n_state = n_time * n_grid
    n_obs = len(obs_y)

    print(f"    Computing localization matrix ({n_state} x {n_obs})...")

    L = np.zeros((n_state, n_obs))

    # For each time step and grid point, compute localization to each observation
    for t_idx in range(n_time):
        state_base = t_idx * n_grid

        # Compute distance from each grid point to each station
        for station, coords in station_coords.items():
            # Find observations from this station
            obs_indices = [i for i, y in enumerate(obs_y) if station in str(y)]

            if obs_indices:
                # Compute distances from all grid points to this station
                distances = haversine_distance(
                    grid_lats, grid_lons,
                    coords['lat'], coords['lon']
                )

                # Compute Gaspari-Cohn weights
                r = distances / cutoff
                weights = gaspari_cohn(r)

                # Apply to localization matrix for this time step
                for obs_idx in obs_indices:
                    L[state_base:state_base + n_grid, obs_idx] = weights

    # Clip to valid range
    L = np.clip(L, 0, 1)

    non_zero = np.count_nonzero(L)
    print(f"    Localization matrix: {non_zero}/{L.size} non-zero elements ({100*non_zero/L.size:.1f}%)")

    return L


def run_etkf_analysis(prior_ensemble, jacobian, observations, config, obs_error_cov_in=None):
    """
    Run ETKF/EnSRF analysis step with optional localization.

    Args:
        prior_ensemble: Prior ensemble dataset
        jacobian: Jacobian dataset
        observations: Observation dataset
        config: Configuration dictionary
        obs_error_cov_in: Pre-loaded observation error covariance (optional)

    Returns:
        posterior_ensemble: Posterior ensemble dataset
    """
    import gc as gc_module

    # Get EnKF parameters from config
    n_members = config.get('n_members', 100)
    localization_cutoff = config.get('localization_cutoff', 500)  # km
    inflation_factor = config.get('inflation_factor', 1.0)
    use_localization = config.get('use_localization', False)
    use_inflation = config.get('use_inflation', True)
    rtps_alpha = config.get('rtps_alpha', 0.0)  # RTPS inflation parameter
    use_ensrf = config.get('use_ensrf', False)  # Use EnSRF instead of ETKF

    method = "EnSRF" if use_ensrf else "ETKF"
    print(f"    {method} parameters:")
    print(f"      n_members: {n_members}")
    print(f"      localization_cutoff: {localization_cutoff} km")
    print(f"      inflation_factor: {inflation_factor}")
    print(f"      rtps_alpha: {rtps_alpha}")
    print(f"      use_localization: {use_localization}")
    print(f"      use_inflation: {use_inflation}")
    print(f"      use_ensrf: {use_ensrf}")

    # Convert ensemble to state matrix
    X_prior = ensemble_to_state_matrix(prior_ensemble)
    n_state, n_members = X_prior.shape

    print(f"    State vector size: {n_state}")
    print(f"    Ensemble members: {n_members}")

    # Use provided observation error covariance or load from file
    obs_error_cov = obs_error_cov_in
    obs_error_cov_loaded = None  # Track if we loaded it for cleanup
    if obs_error_cov is None:
        obs_error_cov_path = os.path.join(config['output_dir'],
                                          f"{config['name']}/observation_error_cov.nc")
        if os.path.exists(obs_error_cov_path):
            print("    Loading observation error covariance...")
            obs_error_cov_loaded = xr.open_dataset(obs_error_cov_path).load()
            obs_error_cov = obs_error_cov_loaded

    # Construct observation operator
    H, y, R, R_diag = construct_observation_operator(jacobian, prior_ensemble, observations, obs_error_cov)
    n_obs = len(y)

    print(f"    Observations: {n_obs}")

    # Apply observation quality control (reject outliers with |innovation| > qc_threshold * sigma)
    qc_enabled = config.get('qc_enabled', True)  # Default: enabled
    if qc_enabled:
        qc_mask, n_rejected, qc_info = quality_control_observations(
            y, H, X_prior, R_diag, config
        )

        # Apply QC mask to observations
        y = y[qc_mask]
        H = H[qc_mask, :]
        R_diag = R_diag[qc_mask]
        R = np.diag(R_diag)

        print(f"    Observations after QC: {len(y)} (rejected {n_rejected})")

    # Create localization matrix if enabled
    localization_matrix = None
    grid_ds_loaded = None  # Track if we loaded grid for cleanup
    if use_localization and localization_cutoff > 0:
        print("    Creating localization matrix...")
        # Load grid dataset for coordinates
        grid_path = config.get('input_dir', '') + "grid/grid.nc"
        if os.path.exists(grid_path):
            grid_ds_loaded = xr.open_dataset(grid_path).load()
            grid_ds = grid_ds_loaded
        else:
            # Use ensemble coordinates as fallback
            grid_ds = prior_ensemble

        localization_matrix = create_obs_localization_matrix(
            jacobian, grid_ds, observations, localization_cutoff
        )

        # Apply QC mask to localization matrix if QC was applied
        # localization_matrix shape: (n_state, n_obs_original)
        # After QC, we need: (n_state, n_obs_kept)
        if qc_enabled:
            localization_matrix = localization_matrix[:, qc_mask]
            print(f"    Localization matrix after QC: {localization_matrix.shape}")

    # Run ETKF or EnSRF analysis with localization
    print(f"    Running {method} analysis...")
    if use_ensrf:
        X_post = ensrf_analysis(X_prior, y, H, R,
                               inflation_factor=inflation_factor,
                               localization_matrix=localization_matrix)
    else:
        X_post = etkf_analysis(X_prior, y, H, R,
                              inflation_factor=inflation_factor,
                              localization_matrix=localization_matrix)

    # Apply RTPS (Relaxation to Prior Spread) inflation if enabled
    # This relaxes posterior anomalies toward prior anomalies
    if use_inflation and rtps_alpha > 0:
        print(f"    Applying RTPS inflation (alpha={rtps_alpha})...")
        # X_post_anom = (1-alpha) * X_post_anom + alpha * X_prior_anom
        x_post_mean = np.mean(X_post, axis=1, keepdims=True)
        x_prior_mean = np.mean(X_prior, axis=1, keepdims=True)

        X_post_anom = X_post - x_post_mean
        X_prior_anom = X_prior - x_prior_mean

        # RTPS: blend posterior and prior anomalies
        X_post_anom = (1 - rtps_alpha) * X_post_anom + rtps_alpha * X_prior_anom

        # Reconstruct posterior ensemble
        X_post = x_post_mean + X_post_anom

    # Apply multiplicative inflation if enabled
    if use_inflation and inflation_factor > 1.0:
        print(f"    Applying multiplicative inflation (factor={inflation_factor})...")
        X_post = multiplicative_inflation(X_post, inflation_factor)

    # Convert back to xarray dataset
    posterior_ensemble = state_matrix_to_ensemble(X_post, prior_ensemble)

    # Explicit cleanup for file handles
    del H, R, R_diag, X_prior, X_post
    if obs_error_cov_loaded is not None:
        del obs_error_cov_loaded
    if grid_ds_loaded is not None:
        del grid_ds_loaded
    gc_module.collect()

    return posterior_ensemble


def run_window_ensrf(prior_ensemble, jacobian, observations, config):
    """
    Run single-window EnSRF analysis.

    This is a wrapper around run_etkf_analysis that provides a cleaner
    interface for the cycling EnSRF driver.

    Args:
        prior_ensemble: xarray Dataset with NEE_ensemble (time, grid, member)
        jacobian: Jacobian dataset for this window
        observations: Observation dataset for this window
        config: Configuration dictionary

    Returns:
        posterior_ensemble: xarray Dataset with updated ensemble
    """
    # Delegate to existing run_etkf_analysis
    return run_etkf_analysis(prior_ensemble, jacobian, observations, config)


def compute_diagnostics(prior_ensemble, posterior_ensemble, true_flux, config):
    """
    Compute diagnostic metrics.

    Args:
        prior_ensemble: Prior ensemble dataset
        posterior_ensemble: Posterior ensemble dataset
        true_flux: True flux dataset (for OSSE)
        config: Configuration dictionary

    Returns:
        diagnostics: Dictionary of diagnostic metrics
    """
    diagnostics = {}

    # Get true flux as reference
    if true_flux is not None:
        x_truth = true_flux['NEE'].stack(x=('time', 'grid')).data

        # Prior diagnostics
        X_prior = ensemble_to_state_matrix(prior_ensemble)
        prior_mean = np.mean(X_prior, axis=1)
        prior_spread = np.std(X_prior, axis=1, ddof=1)

        diagnostics['prior_rmse'] = rmse(prior_mean, x_truth)
        diagnostics['prior_mae'] = np.mean(np.abs(prior_mean - x_truth))
        diagnostics['prior_bias'] = np.mean(prior_mean - x_truth)
        diagnostics['prior_spread'] = np.mean(prior_spread)

        # Posterior diagnostics
        X_post = ensemble_to_state_matrix(posterior_ensemble)
        post_mean = np.mean(X_post, axis=1)
        post_spread = np.std(X_post, axis=1, ddof=1)

        diagnostics['posterior_rmse'] = rmse(post_mean, x_truth)
        diagnostics['posterior_mae'] = np.mean(np.abs(post_mean - x_truth))
        diagnostics['posterior_bias'] = np.mean(post_mean - x_truth)
        diagnostics['posterior_spread'] = np.mean(post_spread)

        # Spread-skill ratios
        diagnostics['prior_spread_skill'] = spread_skill_ratio(X_prior, x_truth)
        diagnostics['posterior_spread_skill'] = spread_skill_ratio(X_post, x_truth)

        # Uncertainty coverage
        post_std = post_spread
        coverage = np.mean(np.abs(post_mean - x_truth) < post_std) * 100
        diagnostics['uncertainty_coverage'] = coverage

        # Degrees of freedom for signal (approximate)
        # DOFS ~ reduction in variance
        prior_var = np.mean(prior_spread**2)
        post_var = np.mean(post_spread**2)
        diagnostics['dofs'] = len(x_truth) * (1 - post_var / prior_var)

    # Print diagnostics
    print('    ...Diagnostics:')
    if true_flux is not None:
        print(f'       Prior RMSE: {diagnostics["prior_rmse"]:.6g}')
        print(f'       Posterior RMSE: {diagnostics["posterior_rmse"]:.6g}')
        print(f'       Uncertainty Coverage (%): {diagnostics["uncertainty_coverage"]:.2f}')
        print(f'       DOFS (approx): {diagnostics["dofs"]:.6g}')
        print(f'       Prior spread-skill: {diagnostics["prior_spread_skill"]:.3f}')
        print(f'       Posterior spread-skill: {diagnostics["posterior_spread_skill"]:.3f}')
    else:
        print('       (No truth available for RMSE diagnostics)')

    return diagnostics


def bayesinv_enkf(year, month, config):
    """
    Run Ensemble Kalman Filter inversion.

    This function performs the EnKF analysis step using the ETKF
    (Ensemble Transform Kalman Filter) algorithm.

    Args:
        year: Year for inversion
        month: Month for inversion
        config: Configuration dictionary
    """
    print('Running Ensemble Kalman Filter inversion:')

    # Load inputs
    print('...Loading input data...')

    # Load prior ensemble
    ensemble_path = os.path.join(config['output_dir'],
                                 f"{config['name']}/prior_ensemble.nc")
    prior_ensemble = xr.open_dataset(ensemble_path).load()

    # Load Jacobian
    jacobian_full = xr.open_dataset(
        os.path.join(config['output_dir'], f"{config['name']}/jacobian.nc")
    )

    # Load observations
    observations_full = xr.open_dataset(
        os.path.join(config['output_dir'], f"{config['name']}/observations.nc")
    )

    # Load true flux (for OSSE)
    true_flux_path = os.path.join(config['output_dir'],
                                  f"{config['name']}/true_flux.nc")
    if os.path.exists(true_flux_path):
        print('...Loading true flux for OSSE...')
        true_flux = xr.open_dataset(true_flux_path).load()
    else:
        true_flux = None

    # Run ETKF analysis
    print('...Running ETKF analysis...')
    posterior_ensemble = run_etkf_analysis(
        prior_ensemble, jacobian_full, observations_full, config
    )

    # Compute posterior mean and uncertainty (extract .data to get numpy arrays)
    post_mean = np.mean(posterior_ensemble['NEE_ensemble'], axis=2).data
    post_std = np.std(posterior_ensemble['NEE_ensemble'], axis=2, ddof=1).data

    # Create posterior flux dataset
    post_flux = xr.Dataset(
        data_vars=dict(
            NEE=(['time', 'grid'], post_mean),
            NEE_unc=(['time', 'grid'], post_std)
        ),
        coords={
            'time': prior_ensemble['time'],
            'year': ('time', prior_ensemble['year'].data),
            't': ('time', prior_ensemble['t'].data),
            'hour': ('time', prior_ensemble['hour'].data),
            'grid': prior_ensemble['grid']
        }
    )

    # Save posterior flux
    print('...Saving posterior flux...')
    save(post_flux, 'post_flux', config)

    # Save posterior ensemble
    save(posterior_ensemble, 'post_ensemble', config)

    # Compute and print diagnostics
    diagnostics = compute_diagnostics(prior_ensemble, posterior_ensemble, true_flux, config)

    # Save diagnostics
    diag_ds = xr.Dataset({
        k: xr.DataArray(v) for k, v in diagnostics.items()
    })
    save(diag_ds, 'enkf_diagnostics', config)

    print('...EnKF inversion complete.')


# -----------------------------------------------------------------------------
