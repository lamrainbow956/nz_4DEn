#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct prior flux error covariance.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import xarray as xr
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import haversine_distances
# Import custom modules
from util_funcs import save
from utils.regional_aggregation import get_region_centroids, get_regional_aggregation_config
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def construct_prior_error_corr_spatial(config, grid):
    """
    Construct spatial prior error correlation matrix
    """
    # Check if regional aggregation is enabled
    use_regional = config.get('use_regional_aggregation', False)

    if config['spatial_corr_len'] is None:
        if use_regional:
            n_regions = config.get('n_grid', 9)
            prior_error_corr_spatial = np.identity(n_regions)
        else:
            unique_indices = np.unique(grid['grididx'].data[~np.isnan(grid['grididx'].data)])
            prior_error_corr_spatial = np.identity(int(len(unique_indices)))
    else:
        if use_regional:
            # Use region centroids for spatial correlation
            n_regions = config.get('n_grid', 9)
            region_map = config.get('region_map', None)
            centroids = get_region_centroids(config, region_map)
            coords_regions = np.array(centroids)
            distance_matrix = 6371 * haversine_distances(np.radians(coords_regions))
        else:
            n_land = int(np.sum(grid['land'].data))
            coords_land = np.array(list(zip(grid['mean_lat'].data[:n_land],
                                            grid['mean_lon'].data[:n_land])))
            distance_matrix_land = 6371 * haversine_distances(np.radians(coords_land))
            distance_matrix = distance_matrix_land

        if config['decay_func'] == 'exponential':
            prior_error_corr_spatial = np.exp(-(distance_matrix / config['spatial_corr_len']))
        if config['decay_func'] == 'spherical':
            prior_error_corr_spatial = np.where(distance_matrix <= float(config['spatial_corr_len']),
                                                1 - (3/2)*(distance_matrix / float(config['spatial_corr_len']))
                                                + (1/2) * (distance_matrix / float(config['spatial_corr_len']))**3,
                                                0)

        if use_regional:
            # No eco_similarity scaling for regional mode
            prior_error_corr_spatial = xr.Dataset({'E': (['x_1', 'x_2'], prior_error_corr_spatial)})
            print(f'...spatial correlation for {n_regions} regions (L={config["spatial_corr_len"]}km)')
            return prior_error_corr_spatial

        if config['scale_by_eco_similarity'] == True:
            # Scale by biome similarity
            biome_similarity = cosine_similarity(np.array([[np.nanmean(np.where(grid['grididx'].data == g,
                                                                                grid[biome].data,
                                                                                np.nan))
                                                            for biome in ['dairy', 'EBF', 'ENF', 'sheep_beef', 'shrub']]
                                                           for g in grid['grid'].data]))
            prior_error_corr_spatial = biome_similarity * prior_error_corr_spatial
        prior_error_corr_spatial = xr.Dataset({'E': (['x_1', 'x_2'], prior_error_corr_spatial)})
    return prior_error_corr_spatial

def construct_prior_error_corr_temporal(config, prior_flux):
    """
    Construct temporal prior error correlation matrix
    """
    n_t = len(prior_flux['time'].data) // 8
    if config['temporal_corr_len'] == None:
        prior_error_corr_temporal_t = np.identity(n_t)
    else:
        distance_matrix_t = pairwise_distances(X=np.expand_dims(np.array(range(1, n_t + 1)), -1), 
                                               Y=np.expand_dims(np.array(range(1, n_t + 1)), -1))
        if config['decay_func'] == 'exponential':
            prior_error_corr_temporal_t = np.exp(-(distance_matrix_t / config['temporal_corr_len']))
        if config['decay_func'] == 'spherical':
            prior_error_corr_temporal_t = np.where(distance_matrix_t <= float(config['temporal_corr_len']), 
                                                   1 - (3/2)*(distance_matrix_t / float(config['temporal_corr_len'])) 
                                                   + (1/2) * (distance_matrix_t / float(config['temporal_corr_len']))**3, 
                                                   0)
    if config['sub_daily_corr_len'] == None:
        prior_error_corr_temporal_h = np.identity(8)
    else:
        h_array = np.array(range(0, 24, 3))
        distance_matrix_h = np.minimum((h_array - h_array[:, None]) % 24, 
                                       (h_array[:, None] - h_array) % 24)
        if config['decay_func'] == 'exponential':
            prior_error_corr_temporal_h = np.exp(-(distance_matrix_h / config['sub_daily_corr_len']))
        if config['decay_func'] == 'spherical':
            prior_error_corr_temporal_h = np.where(distance_matrix_h <= float(config['sub_daily_corr_len']), 
                                                   1 - (3/2)*(distance_matrix_h / float(config['sub_daily_corr_len'])) 
                                                   + (1/2) * (distance_matrix_h / float(config['sub_daily_corr_len']))**3, 
                                                   0)
    prior_error_corr_temporal = np.kron(prior_error_corr_temporal_t, 
                                        prior_error_corr_temporal_h)
    prior_error_corr_temporal = xr.Dataset(data_vars=dict(D=(['x_1', 'x_2'], 
                                                             prior_error_corr_temporal)))
    return prior_error_corr_temporal

def construct_prior_error_cov(year, month, config):
    """
    Construct prior flux error correlation matrices
    """
    print('...constructing prior error covariance matrix...')
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load prior flux
    prior_flux = xr.open_dataset(config['output_dir'] + 
                                 f"{config['name']}/prior_flux.nc")
    # Construct spatial prior error correlation matrix
    prior_error_corr_spatial = construct_prior_error_corr_spatial(config, grid)
    save(prior_error_corr_spatial, 'prior_error_corr_spatial', config)
    # Construct temporal prior error correlation matrix
    prior_error_corr_temporal = construct_prior_error_corr_temporal(config, prior_flux)
    save(prior_error_corr_temporal, 'prior_error_corr_temporal', config)
# -----------------------------------------------------------------------------
