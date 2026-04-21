#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Utility functions for inversion.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
from calendar import monthrange
from datetime import datetime
from datetime import timedelta
import numpy as np
from scipy import ndimage
import xarray as xr
# from dateutil.relativedelta import relativedelta
import os
import yaml
import pandas as pd
# -----------------------------------------------------------------------------

iPrint=False

# -----------------------------------------------------------------------------
def read_configs(filename = "config.yml"):
    """
    Read configuration file
    """
    # Determine workflow directory
    if (os.path.split(os.getcwd())[-1] == "carbonwatchnz-nz-inversion"):
        carbonwatchnz_dir = os.getcwd()
    else:
        carbonwatchnz_dir = os.path.abspath(__file__ + "../../..")
    # Go to workflow directory
    os.chdir(carbonwatchnz_dir)
    # Read config - handle both absolute and relative paths
    if os.path.isabs(filename) or filename.startswith('config/'):
        config_path = os.path.join(carbonwatchnz_dir, filename)
    else:
        config_path = os.path.join(carbonwatchnz_dir, "config", filename)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.loader.SafeLoader)
    return config

def configure(year, month, config):
    """
    Configuration inversion name and start/end dates
    """
    config['name'] = f"{config['name']}_{year}_{month:02}"
    config['start_date'] = f"{year}-{month:02}-01"
    config['end_date'] = f"{year}-{month:02}-{monthrange(year,month)[1]:02}"
    config['start_datetime'] = datetime.strptime(config['start_date'],'%Y-%m-%d')
    config['end_datetime'] = datetime.strptime(config['end_date'],'%Y-%m-%d')
    config['hours_in_period'] = ((config['end_datetime'] 
                                 - config['start_datetime']).days + int(1)) * 24
    config['times'] = [config['start_datetime'] 
                       + timedelta(hours=h) 
                       for h in range(config['hours_in_period'])]
    #### cara revision
    ####config['obs_times'] = config['times'][98:]
    config['obs_times'] = config['times']
    return config

def save(DataArray, filename, config):
    """
    Save output to output directory
    """
    filename = config['output_dir'] + f"{config['name']}/{filename}.nc"
    # Ensure output directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    DataArray.to_netcdf(filename, encoding={var:{'zlib':True,'complevel':9}
                                  for var in DataArray.data_vars})


def grid_sum(a, grid):
    """
    Compute sum over grids
    """
    # Get unique grid indices, including 0 but excluding NaN values
    grididx_flat = grid['grididx'].data.flatten()
    # Include 0 in the unique values, but exclude NaN
    unique_indices = np.unique(grididx_flat[~np.isnan(grididx_flat)])
    unique_indices = unique_indices.astype(int)
    
    # Use the actual unique values instead of range up to max
    return ndimage.labeled_comprehension(
        a, 
        grididx_flat, 
        unique_indices, 
        np.nansum, 
        float, 
        False
    )

def grid_mean(a, grid):
    """
    Compute mean over grids
    """
    # Get unique grid indices, including 0 but excluding NaN values
    grididx_flat = grid['grididx'].data.flatten()
    # Include 0 in the unique values, but exclude NaN
    unique_indices = np.unique(grididx_flat[~np.isnan(grididx_flat)])
    unique_indices = unique_indices.astype(int)
    
    # Use the actual unique values instead of range up to max
    return ndimage.labeled_comprehension(
        a, 
        grididx_flat, 
        unique_indices, 
        np.nanmean, 
        float, 
        False
    )






#def grid_sum(a, grid):
#    """
#    Compute sum over grids
#    """
#    return ndimage.labeled_comprehension(a, grid['grididx'].data.reshape(-1), 
#                                         range(1,int(np.max(grid['grididx'].data))+1), 
#                                         np.nansum, float, False)

#def grid_mean(a, grid):
#    """
#    Compute mean over grids
#    """
#    return ndimage.labeled_comprehension(a, grid['grididx'].data.reshape(-1), 
#                                         range(1,int(np.max(grid['grididx'].data))+1), 
#                                         np.nansum, float, False)

def groupby_sum_multicoords(da, fields):
    """
    Compute sum over multiple time coordinated
    """
    common_dim = da.coords[fields[0]].dims[0]
    tups_arr = np.array(list(zip(*(da[f].values for f in fields))), dtype=object)
    dx = da.assign_coords(time=xr.DataArray(tups_arr, dims=common_dim)).groupby('time').sum()
    dx = dx.assign_coords(year=('time', tups_arr[:, 0]),
                          t=('time', tups_arr[:, 1]),
                          hour=('time', tups_arr[:, 2]))
    return dx

def groupby_mean_multicoords(da, fields):
    """
    Compute mean over multiple time coordinated
    """
    common_dim = da.coords[fields[0]].dims[0]
    tups_arr = np.array(list(zip(*(da[f].values for f in fields))), dtype=object)
    dx = da.assign_coords(time=xr.DataArray(tups_arr, dims=common_dim)).groupby('time').mean()
    dx = dx.assign_coords(year=('time', tups_arr[:, 0]),
                          t=('time', tups_arr[:, 1]),
                          hour=('time', tups_arr[:, 2]))
    return dx

def concentration_to_mole_fraction(dat_C, met):
    """
    Convert concentration units [g CO2 m-3] to mole fraction units [ppm]
    """
    dat_X = ((8.31 / 44) 
             * (dat_C * 1e6) 
             * (1 / met['pressure']) 
             * (met['temperature'] + 273.15))
    return dat_X

def mole_fraction_to_concentration(dat_X, met):
    """
    Convert mole fraction units [ppm] to concentration units [g CO2 m-3]
    """
    dat_C = ((44 / 8.31) 
             * (dat_X * 1e-6) 
             * (met['pressure']) 
             * (1 / (met['temperature'] + 273.15)))
    return dat_C

def debug(str):
    if iPrint:
        print(str)

def get_valid_grid_indices(grid):
    grid_indices = grid['grididx'].data
    return np.unique(grid_indices[~np.isnan(grid_indices)])

def unit_check_summary(values, label):
    values = np.asarray(values)
    finite_vals = values[np.isfinite(values)]
    if finite_vals.size == 0:
        print(f"[unit-check] {label}: no finite values")
        return
    print(
        "[unit-check] "
        f"{label}: min={finite_vals.min():.3e}, "
        f"max={finite_vals.max():.3e}, "
        f"mean={finite_vals.mean():.3e}, "
        f"std={finite_vals.std():.3e}"
    )

def get_nc_files(directory,prefix):
    nc_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".nc") and file.startswith(prefix):
                nc_files.append([os.path.join(root, file)])
    return nc_files

def stilt2dilution(stilt_fp_files,obs_time,time_str,config,grid):
    lat_min = grid['lat'].min().item()
    lat_max = grid['lat'].max().item()
    lon_min = grid['lon'].min().item()
    lon_max = grid['lon'].max().item()
    if len(stilt_fp_files) > 1:
        datasets_by_date = []
        # Generate timestamp with format “YYYY-MM-DD”
        for file_path in stilt_fp_files:
            formatted_paths = ', '.join(file_path)
            nc_filenames = os.path.basename(formatted_paths)
            ds = xr.open_dataset(formatted_paths)
            if 'time' in ds:
                actual_time = pd.to_datetime(ds['time'].values)
                # 获取最后一个时间点，作为start_time
                obs_time_end = obs_time - timedelta(hours=1)
                # 创建完整的时间序列，从start_time往前倒推24小时/改为6小时
                full_time = pd.date_range(end=obs_time_end, periods=config.get('backward_periods', 6), freq='H')
                 # 检查实际时间是否与目标时间对齐
                actual_time_index = pd.DatetimeIndex(actual_time)
                 # 找到需要补充的时间点
                target_times = pd.DatetimeIndex(full_time)
                missing_times = target_times.difference(actual_time_index)
                
                # 补充缺失的数据
                if len(missing_times) > 0:
                    # 创建缺失时间的数据
                    missing_data_vars = {}
                    for var in ds.data_vars:
                        dims = ds[var].dims
                        shape = ds[var].shape

                        # 找到时间维度的索引
                        time_dim_idx = dims.index('time') if 'time' in dims else None

                        if time_dim_idx is not None:
                            new_shape = list(shape)
                            new_shape[time_dim_idx] = len(missing_times)
                            missing_data_vars[var] = (dims, np.full(new_shape, 0))
                        else:
                            # 如果变量没有时间维度，直接复制
                            missing_data_vars[var] = (dims, ds[var].values)

                    missing_data = xr.Dataset(
                        missing_data_vars,
                        coords={
                            'time': missing_times,
                            'lat': ds['lat'],
                            'lon': ds['lon']
                        }
                    )

###以下是为了匹配24h的
#                if len(full_time) > len(actual_time):
#                    missing_times = full_time.difference(actual_time)
#                    missing_data = xr.Dataset(
#                        {
#                            var:
#                            (ds[var].dims,
#                             np.full(
#                                 (len(missing_times), *ds[var].shape[1:]), 0))
#                            for var in ds.data_vars
#                        },
#                        coords={
#                            'time': missing_times,
#                            'lat': ds['lat'],
#                            'lon': ds['lon']
#                        })
#
                    # comcat the part of missing times
                    ds = xr.concat([ds, missing_data],dim='time').sortby('time')
                # 确保只有目标时间范围内的数据
                ds = ds.sel(time=target_times)

            ds = ds.expand_dims('station', axis=0)
            ######### Without Unit transfer########
            ds['foot'] = ds['foot'].expand_dims({'obs_time': [obs_time]})
            if nc_filenames.split('_')[-2] == "280":
                ds = ds.assign_coords(station=np.array(["YC"], dtype=object))
            if nc_filenames.split('_')[-2] == "200":
                ds = ds.assign_coords(station=np.array(["HXW"], dtype=object))
            datasets_by_date.append(ds)
        combine_ds = xr.concat(datasets_by_date, dim='station')
        ##### Unit transfer
        combine_ds['foot'] = combine_ds['foot']*1e6
        #########fillna#########
        combine_ds = combine_ds.fillna(0)
        combine_cropped = combine_ds.sel(lat=slice(lat_min, lat_max),lon=slice(lon_min, lon_max))
        dilution= combine_cropped.interp(lat=grid['lat'],lon=grid['lon'])
        dilution.to_netcdf(f"{config['input_dir']}"+ f"name/footprints/dilution_{time_str}.nc")
    return dilution  


def grid_weight_mean(dilution_data, flux_da, grid):
    """
    Aggregate dilution data to Jacobian grid scale using flux-weighted mean.

    Args:
        dilution_data: dilution values at lat/lon resolution
        flux_da: flux values for weighting
        grid: grid dataset containing grididx

    Returns:
        Aggregated dilution values at Jacobian grid resolution
    """
    if dilution_data.shape != flux_da.shape:
        raise ValueError("dilution_data and flux_da must have the same shape")

    # Compute dilution * flux product
    t1 = dilution_data * flux_da

    # Get grid indices
    grid_indices = grid['grididx'].data.reshape(-1)
    unique_indices = np.unique(grid_indices).astype(int)

    # Compute mean flux per grid
    t2 = ndimage.labeled_comprehension(
         flux_da.reshape(-1),
         grid_indices,
         unique_indices,
         np.nanmean,
         out_dtype=float,
         default=0
     )

    # Compute sum(dilution * flux) per grid
    t3 = ndimage.labeled_comprehension(
         t1.reshape(-1),
         grid_indices,
         unique_indices,
         np.nansum,
         out_dtype=float,
         default=0
     )

    # Compute weighted average: sum(dil*flux) / mean(flux)
    t4 = np.divide(t3, t2, out=np.full_like(t3, np.nan), where=t2 != 0)

    return t4



