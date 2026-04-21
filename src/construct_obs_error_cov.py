#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct observation error covariance.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import pandas as pd
import xarray as xr
# Import custom modules
from util_funcs import save, unit_check_summary
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def construct_obs_error_cov(year, month, config, args = None):
    """
    Construct observation error covariance matrix
    """
    print('...constructing observation error covariance matrix...')
    # Load observations
    observations_full = xr.open_dataset(config['output_dir'] + 
                                        f"{config['name']}/observations.nc")
    observations_full_ = observations_full.stack(y=('station', 'obs_time'))
        
    
    observations_ = observations_full_.dropna(dim = 'y', how = "any")
    # Load prior flux
    prior_flux = xr.open_dataset(config['output_dir'] + 
                                 f"{config['name']}/prior_flux.nc")
    prior_flux_ = prior_flux.stack(x=('time', 'grid'))
    # Load Jacobian
    jacobian_full = xr.open_dataset(config['output_dir'] +
                                    f"{config['name']}/jacobian.nc", chunks='auto')
    jacobian_full_ = jacobian_full.stack(y=('station','obs_time')).stack(x=('time', 'grid'))
    # Load to memory to avoid repeated disk access
    jacobian_full_.load()

    # Select Jacobian at observation times - handle time resolution mismatch
    # Observations may be at 3h resolution while Jacobian is at 1h
    obs_stations = observations_['station'].values
    obs_times = observations_['obs_time'].values

    # Build list of (station, obs_time) tuples from observations
    obs_y_list = list(zip(obs_stations, obs_times))

    # Build list from Jacobian
    jac_stations = jacobian_full_['station'].values
    jac_times = jacobian_full_['obs_time'].values
    jac_y_list = list(zip(jac_stations, jac_times))

    # Find matching indices for both Jacobian and observations
    jac_matching_indices = []
    obs_matching_indices = []
    for obs_idx, obs_y in enumerate(obs_y_list):
        try:
            jac_idx = jac_y_list.index(obs_y)
            jac_matching_indices.append(jac_idx)
            obs_matching_indices.append(obs_idx)
        except ValueError:
            # Try to find nearest time match for same station
            obs_time = obs_y[1]
            station_mask = [j[0] == obs_y[0] for j in jac_y_list]
            station_times = [jac_times[i] for i in range(len(jac_times)) if station_mask[i]]
            if station_times:
                # Find nearest time
                time_diffs = [np.abs(np.datetime64(t) - np.datetime64(obs_time)) for t in station_times]
                nearest_idx = np.argmin(time_diffs)
                # Find actual index in jac_y_list
                for jac_i, (s, t) in enumerate(jac_y_list):
                    if s == obs_y[0] and t == station_times[nearest_idx]:
                        jac_matching_indices.append(jac_i)
                        obs_matching_indices.append(obs_idx)
                        break
            # If no match found, skip this observation

    if len(jac_matching_indices) > 0:
        jacobian_ = jacobian_full_.isel(y=jac_matching_indices)
        # Filter observations to match
        observations_matched = observations_.isel(y=obs_matching_indices)
        print(f'...matched {len(jac_matching_indices)}/{len(obs_y_list)} observations to Jacobian')
    else:
        raise ValueError("No observations matched Jacobian times")

    if config['biosynthType'] == 'None':
        # Load measurement uncertainty
        sd_meas = observations_matched['sd'].data
        # Add background, fossil fuel, and horizontal wind uncertainty
        sd = sd_meas + config['sd_bkgd'] + config['sd_ff'] + config['sd_wind']
        # For non-afternoon observations, assign additional uncertainty to account for
        # planetary boundary layer and nighttime representation errors [fraction of residual]
        innovation = observations_matched['dat_X'].data - jacobian_['H'].data.dot(prior_flux_['NEE'].data)
        sd_pbl = (config['sd_pbl']
                  * np.abs(innovation)
                  * [obs_time.hour not in config['obs_hours']
                      for obs_time in pd.to_datetime(observations_matched['obs_time'].data)])
        sd = sd + sd_pbl
        if config.get('debug_unit_check', False):
            unit_check_summary(observations_matched['dat_X'].data, "observations dat_X (ppm)")
            unit_check_summary(innovation, "innovation (ppm)")
            unit_check_summary(sd_meas, "sd_meas (ppm)")
            unit_check_summary(sd_pbl, "sd_pbl (ppm)")
            print(
                "[unit-check] sd components (ppm, RMS): "
                f"meas={np.sqrt(np.mean(sd_meas**2)):.3e}, "
                f"bkgd={config['sd_bkgd']:.3e}, "
                f"ff={config['sd_ff']:.3e}, "
                f"wind={config['sd_wind']:.3e}, "
                f"pbl={np.sqrt(np.mean(sd_pbl**2)):.3e}, "
                f"total={np.sqrt(np.mean(sd**2)):.3e}"
            )
    # For OSSE, use config parameters to construct observation error
    if config['biosynthType'] != 'None':
        # Check for obs_error_scale in config first (for representativeness error)
        if 'obs_error_scale' in config and config['obs_error_scale'] is not None:
            # Use config-based observation error scale
            print(f'...using obs_error_scale from config: {config["obs_error_scale"]} ppm')
            sd = (observations_matched['dat_X'].data * 0) + config['obs_error_scale']
            # Print summary statistics
            print(f'    Observation error (sd): mean={np.mean(sd):.3f} ppm, std={np.std(sd):.3e} ppm')
        # Override with args.obs if provided for sensitivity testing
        elif args is not None and hasattr(args, 'obs') and args.obs is not None:
            print(f'...constructing observation error covariance matrix. obs: {args.obs}')
            sd = (observations_matched['dat_X'].data * 0) + args.obs
        else:
            # Compute total observation error from config parameters
            sd_meas = observations_matched['sd'].data
            # Add background, fossil fuel, and horizontal wind uncertainty
            sd = sd_meas + config['sd_bkgd'] + config['sd_ff'] + config['sd_wind']
            # For non-afternoon observations, assign additional uncertainty to account for
            # planetary boundary layer and nighttime representation errors [fraction of residual]
            innovation = observations_matched['dat_X'].data - jacobian_['H'].data.dot(prior_flux_['NEE'].data)
            sd_pbl = (config['sd_pbl']
                      * np.abs(innovation)
                      * [obs_time.hour not in config['obs_hours']
                          for obs_time in pd.to_datetime(observations_matched['obs_time'].data)])
            sd = sd + sd_pbl
    # Create observation error covariance matrix
    observation_error_cov = np.diag(sd**2)
    # Save observational error covariance matrix
    observation_error_cov = xr.Dataset(data_vars=dict(R=(['y_1', 'y_2'], 
                                                         observation_error_cov)))
    save(observation_error_cov, 'observation_error_cov', config)
# -----------------------------------------------------------------------------
