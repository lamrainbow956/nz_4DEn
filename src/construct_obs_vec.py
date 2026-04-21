#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct observation vector.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import xarray as xr
from datetime import datetime
# Import custom modules
from util_funcs import save, mole_fraction_to_concentration
from data.obs_preprocessor import ObsPreprocessor
# -----------------------------------------------------------------------------

def construct_obs_vec(year, month, config):
    """
    Construct observation vector
    """
    print('...constructing observation vector...')

    # 使用 ObsPreprocessor 加载观测数据（已包含时间聚合）
    preprocessor = ObsPreprocessor(config)
    observations = preprocessor.load_observations()

    if config['biosynthType'] == 'None':
        # Load background
        background = xr.open_dataset(config['input_dir'] + '/observations/background/' +
                                     f"{config['backgroundType']}_background.nc")
        background = background.sel(obs_time=observations['obs_time'])
        # Load ocean influence
        ocean_influence = xr.open_dataset(config['input_dir'] + '/observations/ocean/' +
                                          'ocean_influence.nc')
        ocean_influence = ocean_influence.reindex_like(observations)
        # Load fossil response
        fossil_resp = xr.open_dataset(config['input_dir'] + 'observations/fossil/' +
                                      f"{config['fossilType']}_fossil_resp.nc")
        fossil_resp = fossil_resp.sel(obs_time=observations['obs_time'])
        # Load in-situ met data
        met_obs = xr.open_dataset(config['input_dir'] + 'met/met_obs.nc')
        met_obs = met_obs.sel(obs_time=observations['obs_time'])
    # Load model met data
    met = xr.open_mfdataset(config['input_dir'] + 'name/met/met_*.nc').load()
    met = met.sel(obs_time=observations['obs_time'])
    # Load synthetic observations
    if config['biosynthType'] != 'None':
        synth_obs = xr.open_dataset(config['input_dir'] + '/observations/synthetic/' +
                                    f"synth_{config['biosynthType']}.nc")
        # For OSSE, use synthetic observations directly.
        # Select only the time steps closest to our obs_times
        if 'obs_time' in synth_obs.dims:
            # Use intersection of times to avoid reindexing issues
            obs_times_list = observations['obs_time'].values
            synth_times_set = set(synth_obs.obs_time.values)
            common_times = [t for t in obs_times_list if t in synth_times_set]
            if len(common_times) > 0:
                synth_obs = synth_obs.sel(obs_time=common_times)
            else:
                # Fallback: use nearest neighbor but drop duplicates
                synth_obs = synth_obs.sel(obs_time=observations['obs_time'], method='nearest')
                # Drop duplicates by keeping first occurrence
                _, unique_indices = np.unique(synth_obs.obs_time.values, return_index=True)
                synth_obs = synth_obs.isel(obs_time=sorted(unique_indices))
    # Merge data into single DataArray
    if config['biosynthType'] != 'None':
        # For OSSE, use synthetic observations (synth_obs already has dat_X)
        # Drop dat_X from met if it exists to avoid conflict
        met_vars = {k: v for k, v in met.data_vars.items() if k != 'dat_X'}
        observations = xr.merge([synth_obs, met_vars], join='inner')
    else:
        observations = xr.merge([observations, background, fossil_resp, ocean_influence,
                                 met, met_obs], join = 'inner')


    observations = observations.transpose('station', 'obs_time')
    # Fill missing in-situ met data with model met data
    if config['biosynthType'] == 'None':
        observations['wind_speed_in_situ'].data = np.nan_to_num(np.where(
            np.isnan(observations['wind_speed_in_situ'].data),
            observations['wind_speed'].data,
            observations['wind_speed_in_situ'].data))
    # Subtract background and fossil response from observations
    if config['biosynthType'] == 'None':
        observations['dat_X'] = (observations['co2']
                                 - observations['background_co2']
                                 - observations['ocean_influence']
                                 - observations['fossil_resp'])
    # Filter by station
    observations = observations.sel(station=config['stations'])
    # Filter by afternoon and/or met
    # For OSSE (biosynthType != 'None'), skip filtering to use all synthetic observations.
    # The filter is designed for quality control of real observations and would create
    # a biased sample when applied to synthetic observations (which have a realistic
    # diurnal cycle that correlates with the filter criteria).
    if config['biosynthType'] == 'None':
        hour_filter = observations['obs_time'].dt.hour.isin(config['obs_hours'])
        met_filter = observations['wind_speed_in_situ'] > config['ws_filter']
        if config['filter_method'] == 'or':
            filter_condition = hour_filter | met_filter
        elif config['filter_method'] == 'and':
            filter_condition = hour_filter & met_filter
        observations['dat_X'] = observations['dat_X'].where(filter_condition, np.nan)
    # For OSSE, do not apply filtering - use all synthetic observations
    # Convert [ppm] to [g CO2 m-3]
    observations['dat_C'] = mole_fraction_to_concentration(observations['dat_X'],
                                                           observations)

    # For OSSE, add dummy sd variable (actual obs error computed in construct_obs_error_cov)
    if config['biosynthType'] != 'None':
        observations['sd'] = xr.zeros_like(observations['dat_X'])

    # Save
    observations = observations.transpose('station', 'obs_time')
    save(observations, 'observations', config)




