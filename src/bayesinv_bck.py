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
    
    jacobian_ = jacobian_full_.sel(y=observations_['y'])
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
                                                              observations_, 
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
                          observations_, 
                          jacobian_covariance_product, 
                          observation_error_cov,
                          config)
    analysis_increment = analysis_increment.assign_coords(**{'time': prior_flux['time']})
    post_flux = (prior_flux[['NEE']] + analysis_increment[['NEE']])
    
    save(post_flux, 'post_flux', config)
    print('...Calculating posterior uncertainties...')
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
    prior_model_observations = jacobian_full_['H'].data.dot(prior_flux['NEE'].stack(x=('time', 'grid')).data)
    prior_model_observations = prior_model_observations
    
    post_model_observations = jacobian_full_['H'].data.dot(post_flux['NEE'].stack(x=('time', 'grid')).data)
    post_model_observations = post_model_observations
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
    true_model_observations = jacobian_full_['H'].data.dot(true_flux['NEE'].stack(x=('time', 'grid')).data)
    true_model_observations = true_model_observations
    true_observations = xr.DataArray(data=true_model_observations, dims=observations_full_.dims, coords=observations_full_.coords).to_dataset(name='dat_X')
    true_observations['dat_C'] = mole_fraction_to_concentration(true_observations['dat_X'],observations_full_)
    true_observations = true_observations.unstack()
    save(true_observations, 'true_observations', config)

# -----------------------------------------------------------------------------
