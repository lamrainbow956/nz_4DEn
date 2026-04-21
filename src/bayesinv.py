#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Run Bayesian inversion.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import pickle
import scipy
from scipy.optimize import bisect
import xarray as xr
# Import custom modules
from util_funcs import save, concentration_to_mole_fraction, mole_fraction_to_concentration, unit_check_summary
from utils.regional_aggregation import aggregate_jacobian_columns, expand_regions_to_grid
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def calc_jacobian_covariance_product_block(j, 
                                           jacobian_blocks, 
                                           jacobian_, 
                                           prior_flux, 
                                           prior_error_corr_temporal, 
                                           prior_error_corr_spatial):
    """
    Calculate block of Jacobian and prior error covariance matrix product
    """
    sum_matrix = np.zeros((np.shape(jacobian_['H'].data)[0], len(np.diag(prior_error_corr_spatial['E'].data))))
    for i in range(0, len(np.diag(prior_error_corr_temporal['D'].data))):
        prior_error_corr_temporal_ij = prior_error_corr_temporal['D'].isel(x_1=i).isel(x_2=j).data
        prior_flux_sd_i = np.diag(prior_flux['NEE_unc'].data[i, :])
        sum_matrix = sum_matrix + prior_error_corr_temporal_ij * jacobian_blocks[i].dot(prior_flux_sd_i)
    prior_flux_sd_j = np.diag(prior_flux['NEE_unc'].data[j, :])
    return (j, sum_matrix.dot(prior_error_corr_spatial['E'].data).dot(prior_flux_sd_j))

def calc_jacobian_covariance_product(jacobian_, 
                                     prior_flux, 
                                     prior_error_corr_temporal, 
                                     prior_error_corr_spatial):
    """
    Calculate product of Jacobian and prior error covariance matrix
    """
    jacobian_blocks = np.split(jacobian_['H'].data, len(prior_flux['time'].data), axis=1)
    jacobian_covariance_product_block_list = []
    for j in range(0, len(np.diag(prior_error_corr_temporal['D'].data))):
        jacobian_covariance_product_block_list.append(calc_jacobian_covariance_product_block(j, 
                                                                                             jacobian_blocks, 
                                                                                             jacobian_, 
                                                                                             prior_flux, 
                                                                                             prior_error_corr_temporal, 
                                                                                             prior_error_corr_spatial))
    jacobian_covariance_product_block_list = list(jacobian_covariance_product_block_list)
    jacobian_covariance_product_block_list.sort(key=lambda x: x[0])
    jacobian_covariance_product_block_list = [x[1] for x in jacobian_covariance_product_block_list]
    jacobian_covariance_product = np.concatenate(jacobian_covariance_product_block_list, axis=1)
    jacobian_covariance_product = xr.Dataset(data_vars=dict(HB=(['y', 'x'], jacobian_covariance_product)))
    return jacobian_covariance_product

def calc_innovation_covariance(jacobian_, 
                               jacobian_covariance_product, 
                               observation_error_cov):
    """
    Calculate innovation covariance matrix
    """
    projected_prior_error_covariance = jacobian_covariance_product['HB'].data.dot(jacobian_['H'].data.T)
    innovation_covariance = projected_prior_error_covariance + observation_error_cov['R'].data
    return innovation_covariance
    
def solve(jacobian_, 
          prior_flux_, 
          observations_, 
          jacobian_covariance_product, 
          observation_error_cov,
          config):
    """
    Calculate analysis increment
    """
    # Calculate prior innovation
    prior_model_observations = jacobian_['H'].data.dot(prior_flux_['NEE'].data)
    if config.get('debug_unit_check', False):
        unit_check_summary(observations_['dat_X'].data, "observations dat_X (ppm)")
        unit_check_summary(prior_model_observations, "modelled observations (ppm)")
    prior_innovation  = observations_['dat_X'].data - prior_model_observations
    
    # Calculate innovation covariance
    innovation_covariance = calc_innovation_covariance(jacobian_, 
                                                       jacobian_covariance_product, 
                                                       observation_error_cov)
    innovation_covariance_cholesky = scipy.linalg.cho_factor(innovation_covariance, 
                                                             overwrite_a=True)
    # Calculate analysis increment
    analysis_increment_ = (
        jacobian_covariance_product['HB'].data.T.dot(
            scipy.linalg.cho_solve(
                innovation_covariance_cholesky,
                prior_innovation,
                overwrite_b=True)))
    analysis_increment = xr.DataArray(data=analysis_increment_, 
                                      dims=prior_flux_.dims, 
                                      coords=prior_flux_.coords).to_dataset(name='NEE').unstack()
    return analysis_increment

def calculate_reduced_chi_squared(sd_scaling, 
                                  jacobian_, 
                                  prior_flux_, 
                                  observations_, 
                                  jacobian_covariance_product, 
                                  observation_error_cov,
                                  config):
    """
    Calculate reduced chi-squared statistic
    """
    # Scale error covariance
    if config['sd_scale'] == 'obs':
        # Scale observation error covariance
        scaled_observation_error_cov = (sd_scaling**2) * observation_error_cov
        # Calculate innovation covariance
        innovation_covariance = calc_innovation_covariance(jacobian_, 
                                                           jacobian_covariance_product, 
                                                           scaled_observation_error_cov)
    if config['sd_scale'] == 'prior':
        # Scale Jacobian covariance product
        scaled_jacobian_covariance_product = (sd_scaling**2) * jacobian_covariance_product
        # Calculate innovation covariance
        innovation_covariance = calc_innovation_covariance(jacobian_, 
                                                           scaled_jacobian_covariance_product, 
                                                           observation_error_cov)
    innovation_covariance_cholesky = scipy.linalg.cho_factor(innovation_covariance, 
                                                             overwrite_a=True)
    # Calculate prior innovation
    prior_model_observations = jacobian_['H'].data.dot(prior_flux_['NEE'].data)
    if config.get('debug_unit_check', False):
        unit_check_summary(observations_['dat_X'].data, "observations dat_X (ppm)")
        unit_check_summary(prior_model_observations, "modelled observations (ppm)")
    prior_innovation  = observations_['dat_X'].data - prior_model_observations
    
    rms_innov = np.sqrt(np.mean(prior_innovation**2))

    # Calculate chi-squared statistic
    chi_sq = prior_innovation.T.dot(scipy.linalg.cho_solve(innovation_covariance_cholesky, 
                                                           prior_innovation))
    # Calculate reduced chi-squared statistic
    reduced_chi_sq = chi_sq / len(observations_['dat_X'].data)
    print(f'   ...sd scaling: {sd_scaling:.4f},' + 
          f'reduced chi^2: {reduced_chi_sq:.4f}')
    return reduced_chi_sq

def calc_daily_covariance(jacobian_, 
                          jacobian_covariance_product,
                          prior_flux, 
                          prior_error_corr_temporal,
                          prior_error_corr_spatial,
                          innovation_covariance_cholesky):
    """
    Calculate daily aggregated posterior error covariance matrix
    """
    jacobian_covariance_product_blocks = np.split(jacobian_covariance_product['HB'].data, 
                                                  len(prior_flux['time'].data), axis=1)
    prior_error_cov_daily_list = []
    post_error_cov_daily_list = []
    t_coords = list(dict.fromkeys(list(zip(prior_flux['year'].data, 
                                           prior_flux['t'].data))))
    for t_coord in t_coords:
        t_ind = np.where((prior_flux['year'].data == t_coord[0]) 
                          & (prior_flux['t'].data == t_coord[1]))[0]
        prior_error_corr_temporal_t = prior_error_corr_temporal['D'].isel(x_1=t_ind).isel(x_2=t_ind).data
        prior_flux_sd_t = prior_flux['NEE_unc'].isel(time=t_ind).data
        prior_error_cov_t = ((prior_flux_sd_t.T.dot(prior_error_corr_temporal_t).dot(prior_flux_sd_t)) 
                             * prior_error_corr_spatial['E'].data) / (8**2)
        jacobian_covariance_product_t = np.sum([jacobian_covariance_product_blocks[t] for t in t_ind], axis=0)
        post_error_cov_t = (prior_error_cov_t 
                            - (((jacobian_covariance_product_t.T.dot(
                                scipy.linalg.cho_solve(
                                    innovation_covariance_cholesky, 
                                    jacobian_covariance_product_t, 
                                    overwrite_b=True)))) / (8**2)))
        prior_error_cov_t = xr.Dataset(data_vars=dict(B=(['grid_1', 'grid_2'], prior_error_cov_t)),
                                        coords=dict(grid_1=(['grid_1'], prior_flux['grid'].data), 
                                                    grid_2=(['grid_2'], prior_flux['grid'].data)))
        prior_error_cov_daily_list.append(prior_error_cov_t)
        post_error_cov_t = xr.Dataset(data_vars=dict(A=(['grid_1', 'grid_2'], post_error_cov_t)),
                                      coords=dict(grid_1=(['grid_1'], prior_flux['grid'].data), 
                                                  grid_2=(['grid_2'], prior_flux['grid'].data)))
        post_error_cov_daily_list.append(post_error_cov_t)
    prior_error_cov_daily = xr.concat(prior_error_cov_daily_list, dim='time')
    post_error_cov_daily = xr.concat(post_error_cov_daily_list, dim='time')
    return prior_error_cov_daily, post_error_cov_daily

def calc_monthly_covariance(jacobian_, 
                            jacobian_covariance_product,
                            prior_flux, 
                            prior_error_corr_temporal,
                            prior_error_corr_spatial,
                            innovation_covariance_cholesky):
    """
    Calculate monthly aggregated posterior error covariance matrix
    """
    k = len(prior_flux['time'].data)
    jacobian_covariance_product_blocks = np.split(jacobian_covariance_product['HB'].data, len(prior_flux['time'].data), axis=1)
    prior_error_cov_m = ((prior_flux['NEE_unc'].data.T.dot(prior_error_corr_temporal['D'].data).dot(prior_flux['NEE_unc'].data)) 
                         * prior_error_corr_spatial['E'].data) / (k**2)
    jacobian_covariance_product_m = np.sum(jacobian_covariance_product_blocks, axis=0)
    post_error_cov_m = (prior_error_cov_m 
                        - (((jacobian_covariance_product_m.T.dot(
                            scipy.linalg.cho_solve(
                                innovation_covariance_cholesky, 
                                jacobian_covariance_product_m, 
                                overwrite_b=True)))) / (k**2)))
    prior_error_cov_monthly = xr.Dataset(data_vars=dict(B=(['grid_1', 'grid_2'], prior_error_cov_m)),
                                          coords=dict(grid_1=(['grid_1'], prior_flux['grid'].data), 
                                                      grid_2=(['grid_2'], prior_flux['grid'].data)))
    post_error_cov_monthly = xr.Dataset(data_vars=dict(A=(['grid_1', 'grid_2'], post_error_cov_m)),
                                        coords=dict(grid_1=(['grid_1'], prior_flux['grid'].data), 
                                                    grid_2=(['grid_2'], prior_flux['grid'].data)))
    return prior_error_cov_monthly, post_error_cov_monthly

def bayesinv(year, month, config):
    """
    Run Bayesian inversion
    """
    print('Running Bayesian inversion:')
    print('...Loading input data...')
    # Load observations
    observations_full = xr.open_dataset(config['output_dir'] +
                                        f"{config['name']}/observations.nc")
    observations_full_ = observations_full.stack(y=('station', 'obs_time'))
    observations_ = observations_full_.dropna('y')
    # Load prior flux
    prior_flux = xr.open_dataset(config['output_dir'] +
                                 f"{config['name']}/prior_flux.nc")
    prior_flux_ = prior_flux.stack(x=('time', 'grid'))
    # Load Jacobian
    jacobian_full = xr.open_dataset(config['output_dir'] +
                                    f"{config['name']}/jacobian.nc")
    jacobian_full_ = jacobian_full.stack(y=('station','obs_time')).stack(x=('time', 'grid'))

    # unit transfer -cara`

    #jacobian_full_['H'] = jacobian_full_['H']*0.00183

    # Select Jacobian at observation times - handle time resolution mismatch
    # Build list of (station, obs_time) tuples from observations
    obs_y_list = list(zip(observations_['station'].values, observations_['obs_time'].values))

    # Build list from Jacobian
    jac_stations = jacobian_full_['station'].values
    jac_times = jacobian_full_['obs_time'].values
    jac_y_list = list(zip(jac_stations, jac_times))

    # Find matching indices for both Jacobian and observations
    # Handle type differences: obs_time may be datetime64 while jac_times are strings
    jac_matching_indices = []
    obs_matching_indices = []
    for obs_idx, obs_y in enumerate(obs_y_list):
        obs_sta = obs_y[0]
        obs_tim = obs_y[1]
        # Convert obs_time to string for comparison if it's datetime64
        if hasattr(obs_tim, 'astype'):
            obs_tim_str = str(obs_tim)[:19]  # '2023-08-01T00:00:00'
        else:
            obs_tim_str = str(obs_tim)

        found = False
        for jac_idx, (jac_sta, jac_tim) in enumerate(jac_y_list):
            jac_tim_str = str(jac_tim)[:19]  # Truncate to 19 chars for comparison
            if str(obs_sta) == str(jac_sta) and obs_tim_str == jac_tim_str:
                jac_matching_indices.append(jac_idx)
                obs_matching_indices.append(obs_idx)
                found = True
                break

        if not found:
            # Try to find nearest time match for same station
            station_mask = [j[0] == obs_sta for j in jac_y_list]
            station_times = [jac_times[i] for i in range(len(jac_times)) if station_mask[i]]
            if station_times:
                # Find nearest time
                time_diffs = [np.abs(np.datetime64(t) - np.datetime64(obs_tim)) for t in station_times]
                nearest_idx = np.argmin(time_diffs)
                # Find actual index in jac_y_list
                for jac_i, (s, t) in enumerate(jac_y_list):
                    if s == obs_sta and t == station_times[nearest_idx]:
                        jac_matching_indices.append(jac_i)
                        obs_matching_indices.append(obs_idx)
                        break

    if len(jac_matching_indices) > 0:
        jacobian_ = jacobian_full_.isel(y=jac_matching_indices)
        # Filter observations to match
        observations_matched = observations_.isel(y=obs_matching_indices)
        print(f'...matched {len(jac_matching_indices)}/{len(obs_y_list)} observations to Jacobian')
    else:
        raise ValueError("No observations matched Jacobian times")

    # Regional aggregation: aggregate Jacobian columns by region
    use_regional = config.get('use_regional_aggregation', False)
    n_grid_original = len(jacobian_full['grid'].data)  # Original grid count (824)

    # Calculate expected time steps from prior flux (for VB full-month inversion)
    n_time_steps_expected = len(prior_flux['time'].data)  # 248 for monthly at 3h resolution

    if use_regional:
        print('...applying regional aggregation to Jacobian...')
        n_regions = config.get('n_grid', 9)
        region_map = config.get('region_map', None)
        jacobian_aggregation_method = config.get('jacobian_aggregation_method', 'sum')

        if region_map is None:
            from utils.regional_aggregation import get_regional_aggregation_config
            n_regions, region_map, region_areas = get_regional_aggregation_config(config)
            config['region_map'] = region_map
            config['region_areas'] = region_areas
            config['n_grid'] = n_regions

        # For VB full-month inversion, we need to build a 2D Jacobian with columns
        # organized as (n_time_steps × n_regions), not (n_offsets × n_grids).
        # The 4D Jacobian has shape (obs_time, station, time=6 offsets, grid).
        # We need to expand it to 2D format where each observation row has
        # non-zero entries only at the 6 flux time positions in the backtracking window.

        # Get observation time mapping
        # jacobian_full_ has stacked coords: y=(station, obs_time), x=(time=6, grid)
        # Selected observations are at indices jac_matching_indices
        n_obs_matched = len(jac_matching_indices)
        n_station_full = len(jacobian_full['station'].values)
        n_obs_time_full = len(jacobian_full['obs_time'].values)  # 744 hourly
        n_offsets = 6  # Flux forecast offsets in 4D Jacobian
        n_grid_full = len(jacobian_full['grid'].data)  # 824

        # Build expanded 2D Jacobian: (n_obs_matched, n_time_steps_expected × n_grid_original)
        # Then aggregate grids to regions: (n_obs_matched, n_time_steps_expected × n_regions)
        print(f'...building 2D Jacobian for VB ({n_obs_matched} obs, {n_time_steps_expected} time steps, {n_grid_original} grids)...')

        # Initialize expanded Jacobian
        H_2d = np.zeros((n_obs_matched, n_time_steps_expected * n_grid_original))

        # For each matched observation, map the 6 offsets to flux time indices
        for row_idx, jac_idx in enumerate(jac_matching_indices):
            # Decode the stacked y index to get (station, obs_time) indices
            obs_idx_flat = jac_idx  # Index in the stacked y dimension
            sta_idx = obs_idx_flat // n_obs_time_full
            obs_time_idx = obs_idx_flat % n_obs_time_full

            # obs_time_idx is hourly (0-743), need to map to 3h prior_flux time (0-247)
            # Each 3h time step corresponds to 3 hourly indices
            # obs_time 0,1,2 -> prior_time 0; obs_time 3,4,5 -> prior_time 1; etc.

            # Get the 6 offset values from the original 4D Jacobian for this observation
            # The 4D Jacobian has shape (obs_time, station, time=6, grid=824)
            H_row_orig = jacobian_full['H'].isel(
                obs_time=obs_time_idx,
                station=sta_idx
            ).data  # Shape: (6, 824)

            for offset in range(n_offsets):
                # Flux hour = obs_hour - offset
                flux_hour_idx = obs_time_idx - offset

                if 0 <= flux_hour_idx < n_obs_time_full:
                    # Map hourly flux index to 3h prior_flux time index
                    # Hour 0-2 -> time 0, Hour 3-5 -> time 1, etc.
                    prior_time_idx = flux_hour_idx // 3

                    if 0 <= prior_time_idx < n_time_steps_expected:
                        # Get grid values for this offset (shape: 824,)
                        offset_vals = H_row_orig[offset, :]  # Shape: (824,)

                        # Place at correct position in 2D Jacobian
                        col_start = prior_time_idx * n_grid_original
                        H_2d[row_idx, col_start:col_start + n_grid_original] += offset_vals

        print(f'...2D Jacobian built: shape {H_2d.shape}')

        # Now aggregate grids to regions
        H_original = H_2d
        n_cols_final = H_original.shape[1]
        n_time_steps = n_cols_final // n_grid_original

        H_regional = aggregate_jacobian_columns(H_original, region_map, n_regions, n_time_steps, jacobian_aggregation_method)
        print(f'...Jacobian aggregated: {n_grid_original} grids -> {n_regions} regions')

        # Create regional jacobian dataset
        jacobian_regional = xr.Dataset(
            data_vars={'H': (['y', 'x'], H_regional)},
            coords={'y': jacobian_['y'].data, 'x': np.arange(H_regional.shape[1])}
        )
        jacobian_ = jacobian_regional
        prior_flux_ = prior_flux.stack(x=('time', 'grid'))  # Already regional from construct_flux_vec

    # Load prior error correlation matrices
    prior_error_corr_spatial = xr.open_dataset(config['output_dir'] +
                                               f"{config['name']}/prior_error_corr_spatial.nc")
    prior_error_corr_temporal = xr.open_dataset(config['output_dir'] +
                                                f"{config['name']}/prior_error_corr_temporal.nc")
    # Load observation error covariance matrix
    observation_error_cov = xr.open_dataset(config['output_dir'] +
                                            f"{config['name']}/observation_error_cov.nc")
    print('...Calculating Jacobian covariance product...')

    jacobian_covariance_product = calc_jacobian_covariance_product(jacobian_,
                                                                   prior_flux,
                                                                   prior_error_corr_temporal,
                                                                   prior_error_corr_spatial)
    print('...Scaling error covariance...')
    if config['optchi2'] == True:
        try:
            sd_scaling = bisect(lambda sd_scaling:
                                calculate_reduced_chi_squared(sd_scaling,
                                                              jacobian_,
                                                              prior_flux_,
                                                              observations_matched,
                                                              jacobian_covariance_product,
                                                              observation_error_cov,
                                                              config) - 1,
                                           a=0.001, b=1000, xtol=0.001)
        except ValueError as e:
            print('   ...failed to scale error covariance...')
            sd_scaling = 1
        with open(config['output_dir'] +
                  '{}/sd_scaling.pkl'.format(config['name']), 'wb') as file:
            pickle.dump(sd_scaling, file)
        if config['sd_scale'] == 'obs':
            observation_error_cov = (sd_scaling**2) * observation_error_cov
        if config['sd_scale'] == 'prior':
            jacobian_covariance_product = (sd_scaling**2) * jacobian_covariance_product
            prior_flux['NEE_unc'] = sd_scaling * prior_flux['NEE_unc']
            prior_flux_['NEE_unc'] = sd_scaling * prior_flux_['NEE_unc']
    print('...Calculating innovation covariance...')
    innovation_covariance = calc_innovation_covariance(jacobian_,
                                                       jacobian_covariance_product,
                                                       observation_error_cov)
    innovation_covariance_cholesky = scipy.linalg.cho_factor(innovation_covariance,
                                                             overwrite_a=True)
    print('...Calculating posterior flux...')
    analysis_increment = solve(jacobian_,
                          prior_flux_,
                          observations_matched,
                          jacobian_covariance_product,
                          observation_error_cov,
                          config)
    analysis_increment = analysis_increment.assign_coords(**{'time': prior_flux['time']})
    post_flux = (prior_flux[['NEE']] + analysis_increment[['NEE']])

    # Regional aggregation: keep posterior in regional format, only expand for specific calculations
    if use_regional:
        print('...preparing regional flux expansion for observation calculation...')
        region_map = config.get('region_map', None)

        # Expand regional flux to grid scale ONLY for observation calculation
        # The main post_flux remains in regional format for post-processing
        post_flux_grid = post_flux['NEE'].data
        post_flux_expanded = expand_regions_to_grid(post_flux_grid, region_map, n_grid_original)

        # Also expand prior flux for observation calculation
        prior_flux_grid = prior_flux['NEE'].data
        prior_flux_expanded = expand_regions_to_grid(prior_flux_grid, region_map, n_grid_original)

        # Create expanded datasets for observation calculation only
        prior_flux_expanded_ds = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], prior_flux_expanded)},
            coords={
                'time': prior_flux['time'].data,
                'year': prior_flux['year'].data,
                't': prior_flux['t'].data,
                'hour': prior_flux['hour'].data,
                'grid': np.arange(n_grid_original)
            }
        )
        post_flux_expanded_ds = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], post_flux_expanded)},
            coords={
                'time': prior_flux['time'].data,
                'year': prior_flux['year'].data,
                't': prior_flux['t'].data,
                'hour': prior_flux['hour'].data,
                'grid': np.arange(n_grid_original)
            }
        )
        print(f'...regional flux prepared for expansion: {n_regions} regions -> {n_grid_original} grids (for obs calculation only)')

    save(post_flux, 'post_flux', config)
    print('...Calculating posterior uncertainties...')

    # For regional mode, skip daily/monthly covariance (not yet supported)
    if use_regional:
        print('...skipping daily/monthly covariance calculation for regional mode...')
    else:
        prior_error_cov_daily, post_error_cov_daily = calc_daily_covariance(jacobian_,
                                                                            jacobian_covariance_product,
                                                                            prior_flux,
                                                                            prior_error_corr_temporal,
                                                                            prior_error_corr_spatial,
                                                                            innovation_covariance_cholesky)
        save(prior_error_cov_daily, 'prior_error_cov_daily', config)
        save(post_error_cov_daily, 'post_error_cov_daily', config)
        prior_error_cov_monthly, post_error_cov_monthly = calc_monthly_covariance(jacobian_,
                                                                                  jacobian_covariance_product,
                                                                                  prior_flux,
                                                                                  prior_error_corr_temporal,
                                                                                  prior_error_corr_spatial,
                                                                                  innovation_covariance_cholesky)
        save(prior_error_cov_monthly, 'prior_error_cov_monthly', config)
        save(post_error_cov_monthly, 'post_error_cov_monthly', config)

    print('...Calculating posterior model observations...')
    # Compute model observations from 4D Jacobian and monthly flux
    # The 4D Jacobian H[obs_time, station, offset, grid] represents sensitivity
    # to flux at (obs_time - offset, grid). We need to sum over offsets for each obs.
    def compute_model_observations(jac_4d, flux_monthly, obs_indices=None):
        """
        Compute model observations from 4D Jacobian and monthly flux.

        Args:
            jac_4d: 4D Jacobian Dataset with H variable (obs_time, station, offset, grid)
            flux_monthly: Monthly flux Dataset with NEE variable (time, grid)
            obs_indices: Optional list of (obs_time_idx, station_idx) tuples to compute

        Returns:
            model_obs: (n_obs,) model observations for specified indices
        """
        n_obs_time = jac_4d.sizes['obs_time']
        n_station = jac_4d.sizes['station']
        n_offsets = jac_4d.sizes['time']
        n_grid = jac_4d.sizes['grid']
        n_flux_time = flux_monthly.sizes['time']

        if obs_indices is None:
            # Compute for all observations
            model_obs = np.zeros(n_obs_time * n_station)
            for sta in range(n_station):
                for obs_t in range(n_obs_time):
                    obs_idx = obs_t * n_station + sta
                    for offset in range(n_offsets):
                        flux_t = obs_t - offset  # Flux time index (hourly)
                        if 0 <= flux_t < n_obs_time:
                            # Map hourly flux index to 3h flux index
                            flux_3h_idx = flux_t // 3
                            if 0 <= flux_3h_idx < n_flux_time:
                                # Get Jacobian values for this offset (all grids)
                                H_offset = jac_4d['H'].isel(obs_time=obs_t, station=sta, time=offset).data
                                # Get flux values for this time (all grids)
                                flux_vals = flux_monthly['NEE'].isel(time=flux_3h_idx).data
                                # Dot product
                                model_obs[obs_idx] += np.sum(H_offset * flux_vals)
            return model_obs
        else:
            # Compute only for specified (obs_time, station) indices
            model_obs = np.zeros(len(obs_indices))
            for i, (obs_t, sta) in enumerate(obs_indices):
                for offset in range(n_offsets):
                    flux_t = obs_t - offset  # Flux time index (hourly)
                    if 0 <= flux_t < n_obs_time:
                        # Map hourly flux index to 3h flux index
                        flux_3h_idx = flux_t // 3
                        if 0 <= flux_3h_idx < n_flux_time:
                            # Get Jacobian values for this offset (all grids)
                            H_offset = jac_4d['H'].isel(obs_time=obs_t, station=sta, time=offset).data
                            # Get flux values for this time (all grids)
                            flux_vals = flux_monthly['NEE'].isel(time=flux_3h_idx).data
                            # Dot product
                            model_obs[i] += np.sum(H_offset * flux_vals)
            return model_obs

    # Build list of (obs_time_idx, station_idx) for matched observations
    matched_obs_indices = []
    for jac_idx in jac_matching_indices:
        sta_idx = jac_idx // n_obs_time_full
        obs_time_idx = jac_idx % n_obs_time_full
        matched_obs_indices.append((obs_time_idx, sta_idx))

    # Use expanded flux for observation calculation in regional mode
    if use_regional:
        post_flux_for_obs = post_flux_expanded_ds
        prior_flux_for_obs = prior_flux_expanded_ds
    else:
        post_flux_for_obs = post_flux
        prior_flux_for_obs = prior_flux

    post_model_observations = compute_model_observations(jacobian_full, post_flux_for_obs, matched_obs_indices)
    post_model_observations = post_model_observations

    # For prior observations, use expanded prior if regional mode
    prior_model_observations = compute_model_observations(jacobian_full, prior_flux_for_obs, matched_obs_indices)
    prior_model_observations = prior_model_observations

    prior_observations = xr.DataArray(data=prior_model_observations,
                                      dims=observations_full_.dims,
                                      coords=observations_full_.coords).to_dataset(name='dat_X')
    prior_observations['dat_C'] = mole_fraction_to_concentration(prior_observations['dat_X'],
                                                                 observations_full_)
    prior_observations = prior_observations.unstack()
    save(prior_observations, 'prior_observations', config)
    post_observations = xr.DataArray(data=post_model_observations,
                                      dims=observations_full_.dims,
                                      coords=observations_full_.coords).to_dataset(name='dat_X')
    post_observations['dat_C'] = mole_fraction_to_concentration(post_observations['dat_X'],
                                                                observations_full_)
    post_observations = post_observations.unstack()
    save(post_observations, 'post_observations', config)


    true_flux = xr.open_dataset(config['output_dir']+f"{config['name']}/true_flux.nc")
    # Expand true flux for regional mode observation calculation
    if use_regional:
        true_flux_grid = true_flux['NEE'].data
        true_flux_expanded = expand_regions_to_grid(true_flux_grid, region_map, n_grid_original)
        true_flux_expanded_ds = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], true_flux_expanded)},
            coords={
                'time': prior_flux['time'].data,
                'year': prior_flux['year'].data,
                't': prior_flux['t'].data,
                'hour': prior_flux['hour'].data,
                'grid': np.arange(n_grid_original)
            }
        )
        true_model_observations = compute_model_observations(jacobian_full, true_flux_expanded_ds, matched_obs_indices)

        # For RMSE calculation, aggregate true flux to regions
        from utils.regional_aggregation import aggregate_flux_to_regions
        region_areas = config.get('region_areas', None)
        if region_areas is None:
            from utils.regional_aggregation import get_regional_aggregation_config
            _, _, region_areas = get_regional_aggregation_config(config)
        flux_aggregation_method = config.get('flux_aggregation_method', 'mean')
        true_flux_region = aggregate_flux_to_regions(
            true_flux_grid, region_map, n_regions, region_areas, flux_aggregation_method
        )
        true_flux_for_stats = xr.Dataset(
            data_vars={'NEE': (['time', 'grid'], true_flux_region)},
            coords={
                'time': prior_flux['time'].data,
                'year': prior_flux['year'].data,
                't': prior_flux['t'].data,
                'hour': prior_flux['hour'].data,
                'grid': np.arange(n_regions)
            }
        )
        x_truth = true_flux_for_stats['NEE'].data
    else:
        true_model_observations = compute_model_observations(jacobian_full, true_flux, matched_obs_indices)
        x_truth = true_flux['NEE'].data
    true_model_observations = true_model_observations
    true_observations = xr.DataArray(data=true_model_observations, dims=observations_full_.dims, coords=observations_full_.coords).to_dataset(name='dat_X')
    true_observations['dat_C'] = mole_fraction_to_concentration(true_observations['dat_X'],observations_full_)
    true_observations = true_observations.unstack()
    save(true_observations, 'true_observations', config)

    # For diagnostics, use consistent spatial format (regional for regional mode)
    if use_regional:
        x_prior = prior_flux['NEE'].data  # Regional (9 grids)
        x_post = post_flux['NEE'].data    # Regional (9 grids)
        # x_truth was already computed above for regional mode
    else:
        x_prior = prior_flux['NEE'].data
        x_post = post_flux['NEE'].data
        x_truth = true_flux['NEE'].data

    prior_rmse = np.sqrt(np.mean((x_prior - x_truth) ** 2))
    posterior_rmse = np.sqrt(np.mean((x_post - x_truth) ** 2))

    # Note: HB and DOFS calculation uses regional Jacobian in regional mode
    hb = jacobian_covariance_product['HB'].data
    s_inv_hb = scipy.linalg.cho_solve(innovation_covariance_cholesky, hb)

    if use_regional:
        # For regional mode, keep variance in regional format
        post_variance_region = (prior_flux_['NEE_unc'].data ** 2) - np.sum(hb * s_inv_hb, axis=0)
        post_variance_region = np.maximum(post_variance_region, 0.0)
        sigma_post = np.sqrt(post_variance_region).reshape(x_post.shape)
    else:
        post_variance = (prior_flux_['NEE_unc'].data ** 2) - np.sum(hb * s_inv_hb, axis=0)
        post_variance = np.maximum(post_variance, 0.0)
        sigma_post = np.sqrt(post_variance).reshape(x_post.shape)

    uncertainty_coverage = np.mean(np.abs(x_post - x_truth) < sigma_post) * 100.0

    s_inv_h = scipy.linalg.cho_solve(innovation_covariance_cholesky, jacobian_['H'].data)
    dofs = np.sum(hb * s_inv_h)

    print('...Diagnostics:')
    print(f'   Prior RMSE: {prior_rmse:.6g}')
    print(f'   Posterior RMSE: {posterior_rmse:.6g}')
    print(f'   Uncertainty Coverage (%): {uncertainty_coverage:.2f}')
    print(f'   DOFS: {dofs:.6g}')

# -----------------------------------------------------------------------------
