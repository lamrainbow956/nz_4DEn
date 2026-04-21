#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct flux vector.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import pandas as pd
import xarray as xr
import os
# Import custom modules
from util_funcs import save, grid_sum, groupby_mean_multicoords, get_valid_grid_indices
from utils.regional_aggregation import (
    aggregate_flux_to_regions,
    expand_regions_to_grid,
    get_regional_aggregation_config
)
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def process_flux(config, grid, biopriorType=None, input_path=None):
    """
    Process flux
    """
    try:
        # Load flux
        if input_path is None:
            input_path = os.path.join(
                config['input_dir'],
                f"priors/priors/land/{biopriorType}",
                "prior_*.nc"
            )
        flux = xr.open_mfdataset(input_path).sel(time=slice(config['times'][0], config['times'][-1])).load()
        
        # Aggregate in space
        t1 = (flux['NEE'] * grid['area']).data.reshape(len(flux['time'].data), -1)
        #t1 = flux['NEE'].data.reshape(len(flux['time'].data), -1)
        unique_indices = get_valid_grid_indices(grid)
       
        t2 = grid['gridarea'].data
        t3 = np.apply_along_axis(grid_sum, 1, t1, grid=grid)
        flux_data = t3/t2
        flux = xr.Dataset(
            data_vars=dict(NEE=(['time', 'grid'], flux_data)),
            coords=dict(
            time=(['time'], pd.to_datetime(flux['time'].data)),
                grid=(['grid'], np.arange(len(unique_indices)))  # 使用唯一值的数量
             )
         )
#        flux = xr.Dataset(
#            data_vars=dict(NEE=(['time', 'grid'], flux_data)),
#            coords=dict(
#                time=(['time'], pd.to_datetime(flux['time'].data)),
#                grid=(['grid'], np.arange(1, int(np.max(grid['grididx'].data)) + 1))
#            )
#        )
        
        # Aggregate in time
        flux = flux.resample(time=config['sub_daily_agg'], origin=0).mean(dim='time')
        
        if config['temp_agg'] == 'day':
            flux = flux.assign_coords({
                'year': ('time', flux['time.year'].data),
                't': ('time', flux['time.dayofyear'].data),
                'hour': ('time', flux['time.hour'].data)
            })
        else:
            flux = groupby_mean_multicoords(da=flux, fields=[
                'time.year',
                f"time.{config['temp_agg']}",
                'time.hour'
            ])[['NEE']]
        
        flux = xr.Dataset(
            data_vars=dict(NEE=(['time', 'grid'], flux['NEE'].data)),
            coords=dict(
                time=(['time'], np.arange(1, np.size(flux['time'].data) + 1)),
                year=(['time'], flux['year'].data),
                t=(['time'], flux['t'].data),
                hour=(['time'], flux['hour'].data),
                grid=(['grid'], np.arange(len(unique_indices)))
            )
        )
        
        return flux
    
    except Exception as e:
        print(f"Error processing flux: {e}")
        raise





#def process_flux(config, grid, biopriorType):
#    """
#    Process flux
#    """
#    # Load flux
#    flux = xr.open_mfdataset(config['input_dir'] + 
#                             f"priors/priors/land/{biopriorType}/" + 
#                             "prior_*.nc").sel(time=slice(config['times'][0], 
#                                                          config['times'][-1])).load()
#    # Aggregate in space
#    t1 = (flux['NEE'] * grid['area']).data.reshape(len(flux['time'].data), -1)
#    t2 = grid['gridarea'].data
#    t3 = np.apply_along_axis(grid_sum, 1, t1, grid=grid)
#    flux_data = t3/t2 
#    flux = xr.Dataset(data_vars=dict(NEE=(['time', 'grid'], 
#                                          flux_data)),
#                      coords=dict(time=(['time'], pd.to_datetime(flux['time'].data)),
#                                  grid=(['grid'], np.arange(1, int(np.max(grid['grididx'].data)) + 1))))
#    # Aggregate in time
#    flux = flux.resample(time=config['sub_daily_agg'], origin=0).mean(dim='time')
#    if config['temp_agg'] == 'day':
#        flux = flux.assign_coords({'year': ('time', flux['time.year'].data),
#                                   't': ('time', flux['time.dayofyear'].data),
#                                   'hour': ('time', flux['time.hour'].data)})
#    else:
#        flux = groupby_mean_multicoords(da=flux, fields=['time.year', 
#                                                         f"time.{config['temp_agg']}", 
#                                                         'time.hour'])[['NEE']]
#    flux = xr.Dataset(data_vars=dict(NEE=(['time', 'grid'], 
#                                          flux['NEE'].data)),
#                      coords=dict(time=(['time'], np.arange(1, np.size(flux['time'].data) + 1)),
#                                  year=(['time'], flux['year'].data),
#                                  t=(['time'], flux['t'].data),
#                                  hour=(['time'], flux['hour'].data),
#                                  grid=(['grid'], np.arange(1, int(np.max(grid['grididx'].data)) + 1))))
#    return flux

def construct_flux_vec(year, month, config, args = None):
    """
    Construct flux vector
    """
    print('...constructing flux vector...')
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # For OSSE, save 'true' flux vector (saved at end of function)
    if config['biosynthType'] != 'None':
        pass  # true_flux is processed and saved at the end of this function
    # Save prior flux vector
    if config['biopriorType'] != 'None':
        prior_input_path = config.get('prior_flux')
        if prior_input_path:
            prior_flux = process_flux(config, grid, input_path=prior_input_path)
        else:
            prior_flux = process_flux(config, grid, config['biopriorType'])

        # Apply flux scaling factor to prior flux itself (for sensitivity testing)
        # Priority: config flux_scale > command-line args.flux > default 1.0
        # Config file takes priority since it's more specific to the test case
        flux_scale = 1.0
        if args is not None and hasattr(args, 'flux') and args.flux is not None:
            flux_scale = args.flux  # Default from command-line
        if config.get('flux_scale') is not None:
            flux_scale = config['flux_scale']  # Config overrides command-line default
            print(f'...using flux_scale from config: {flux_scale}')
        elif args is not None and hasattr(args, 'flux') and args.flux is not None:
            print(f'...applying flux scaling factor from command-line: {flux_scale}')
        prior_flux['NEE'].data = prior_flux['NEE'].data * flux_scale

        # Load true flux for OSSE uncertainty assignment (if needed)
        true_flux = None
        if config['biosynthType'] != 'None':
            true_input_path = config.get('true_flux_path')
            if true_input_path:
                true_flux = process_flux(config, grid, input_path=true_input_path)
            else:
                true_flux = process_flux(config, grid, config['biosynthType'])

        # For OSSE with different prior/true, assign uncertainty as flux fraction
        if (config['biopriorType'] == 'SiB4') and (config['biosynthType'] == 'Biome_CenW'):
            prior_flux['NEE_unc'] = np.abs(true_flux['NEE']) * 0.5 * flux_scale
            print(f'...constructing flux uncertainty... 50% of true flux * {flux_scale}')

        # For OSSE with same prior/true (algorithm testing), use fraction of true flux
        elif config['biopriorType'] == config['biosynthType']:
            prior_flux['NEE_unc'] = np.abs(true_flux['NEE']) * 0.5 * flux_scale
            print(f'...constructing flux uncertainty... 50% of true flux * {flux_scale}')

        # For real data inversion, assign fixed uncertainty of 25 umol CO2 m-2 s-1
        else:
            prior_flux['NEE_unc'] = (prior_flux['NEE'] * 0) + (25 * 1e-6) * flux_scale
            print(f'...constructing flux uncertainty... 25 umol CO2 m-2 s-1 * {flux_scale}')

        # Assign minimum uncertainty of 1 μg CO2 m-2 s-1
        prior_flux['NEE_unc'].data = np.maximum(prior_flux['NEE_unc'].data, 1e-6)
        prior_flux = prior_flux.transpose('time', 'grid')

        # Regional aggregation: aggregate grid flux to regional flux
        if config.get('use_regional_aggregation', False):
            print('...applying regional aggregation to prior flux...')
            n_regions, region_map, region_areas = get_regional_aggregation_config(config)
            flux_aggregation_method = config.get('flux_aggregation_method', 'mean')

            # Store region map in config for later use
            config['region_map'] = region_map
            config['region_areas'] = region_areas
            config['n_grid'] = n_regions  # State dimension is number of regions

            # Aggregate NEE and NEE_unc
            prior_flux_grid = prior_flux['NEE'].data.copy()
            prior_unc_grid = prior_flux['NEE_unc'].data.copy()

            prior_flux_region = aggregate_flux_to_regions(
                prior_flux_grid, region_map, n_regions, region_areas, flux_aggregation_method
            )
            prior_unc_region = aggregate_flux_to_regions(
                prior_unc_grid, region_map, n_regions, region_areas, flux_aggregation_method
            )

            # Create new dataset with regional dimensions
            prior_flux = xr.Dataset(
                data_vars=dict(
                    NEE=(['time', 'grid'], prior_flux_region),
                    NEE_unc=(['time', 'grid'], prior_unc_region)
                ),
                coords=dict(
                    time=(['time'], prior_flux['time'].data),
                    year=(['time'], prior_flux['year'].data),
                    t=(['time'], prior_flux['t'].data),
                    hour=(['time'], prior_flux['hour'].data),
                    grid=(['grid'], np.arange(n_regions))
                )
            )
            print(f'...regional aggregation: {len(prior_flux_grid[0])} grids -> {n_regions} regions')

        save(prior_flux, 'prior_flux', config)

    # Save true flux for OSSE or reference
    # true_flux may have been loaded earlier for uncertainty calculation
    if config['biosynthType'] != 'None':
        if true_flux is None:
            true_input_path = config.get('true_flux_path')
            if true_input_path:
                true_flux = process_flux(config, grid, input_path=true_input_path)
            else:
                true_flux = process_flux(config, grid, config['biosynthType'])
        true_flux = true_flux.transpose('time', 'grid')
        save(true_flux, 'true_flux', config)
# -----------------------------------------------------------------------------
