#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Plot cycling EnSRF output.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

"""
Plotting functions for cycling EnSRF output.

This module provides visualization for:
- Prior vs posterior flux comparison
- Cycling diagnostics time series
- Concentration comparison at stations
- Uncertainty reduction maps
"""

from astropy.convolution import convolve, Gaussian2DKernel
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os
import warnings
import xarray as xr

# Suppress specific warnings
warnings.filterwarnings(action='ignore', message='.*Mean of empty slice*')
warnings.filterwarnings(action='ignore', message='.*divide by zero*')


def _setup_map_ax(figsize=(10, 8)):
    """
    Create map axes with Cartopy Mercator projection for New Zealand region.

    Parameters
    ----------
    figsize : tuple
        Figure size in inches (default: (10, 8))

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    ax : matplotlib.axes.Axes
        Map axes with Mercator projection
    gl : cartopy.mpl.gridliner.Gridliner
        Gridliner object
    """
    plt.style.use('default')
    fig = plt.figure(figsize=figsize)
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))

    # Set extent for New Zealand region (Southern Hemisphere)
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')

    # Add gridlines
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 8, 'color': 'k'}
    gl.ylabel_style = {'size': 8, 'color': 'k'}

    return fig, ax, gl


def _apply_smoothing(data, land_mask, sigma=1):
    """
    Apply 2D Gaussian smoothing, preserving NaN for ocean.

    Parameters
    ----------
    data : numpy.ndarray
        2D array of data to smooth
    land_mask : numpy.ndarray
        Boolean mask (True for land, False for ocean)
    sigma : float
        Gaussian kernel standard deviation (default: 1)

    Returns
    -------
    smoothed : numpy.ndarray
        Smoothed data with NaN preserved over ocean
    """
    # Mask ocean as NaN
    masked_data = np.where(land_mask, data, np.nan)
    # Apply Gaussian smoothing
    smoothed = convolve(masked_data, Gaussian2DKernel(sigma), preserve_nan=True)
    return smoothed


def _ensure_plot_dir(config):
    """
    Ensure plot output directory exists.

    Parameters
    ----------
    config : dict
        Configuration dictionary with 'output_dir' and 'name'

    Returns
    -------
    plot_dir : str
        Path to plot output directory
    """
    plot_dir = os.path.join(config['output_dir'], config['name'], 'plots', 'cycling')
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir


def _grid_to_2d(data_1d, grid):
    """
    Convert 1D grid data to 2D lat/lon format using grididx mapping.

    Parameters
    ----------
    data_1d : numpy.ndarray
        1D array with shape (grid,) or 2D array with shape (time, grid)
    grid : xarray.Dataset
        Grid dataset with grididx (lat, lon) -> grid mapping and land mask

    Returns
    -------
    data_2d : numpy.ndarray
        2D array with shape (lat, lon) or (time, lat, lon)
        Ocean points filled with NaN
    """
    grididx = grid['grididx'].values.astype(int)  # (lat, lon)
    land = grid['land'].values  # (lat, lon) - 1 for land, 0 for ocean

    # Get unique grididx values for land and create reverse mapping
    # grididx values are not contiguous 0-823, so we need to remap
    land_indices = np.unique(grididx[land == 1])
    reverse_map = {idx: i for i, idx in enumerate(sorted(land_indices))}

    # Create contiguous grididx for land pixels
    contiguous_grididx = np.full_like(grididx, -1)
    for lat in range(grididx.shape[0]):
        for lon in range(grididx.shape[1]):
            if land[lat, lon] == 1:
                contiguous_grididx[lat, lon] = reverse_map[grididx[lat, lon]]

    if data_1d.ndim == 1:
        # Single field: (grid,) -> (lat, lon)
        data_2d = np.full((grid.sizes['lat'], grid.sizes['lon']), np.nan)
        land_mask = land == 1
        for lat in range(grid.sizes['lat']):
            for lon in range(grid.sizes['lon']):
                if land_mask[lat, lon]:
                    grid_idx = contiguous_grididx[lat, lon]
                    data_2d[lat, lon] = data_1d[grid_idx]
    else:
        # Time series: (time, grid) -> (time, lat, lon)
        n_time = data_1d.shape[0]
        data_2d = np.full((n_time, grid.sizes['lat'], grid.sizes['lon']), np.nan)
        land_mask = land == 1
        for t in range(n_time):
            for lat in range(grid.sizes['lat']):
                for lon in range(grid.sizes['lon']):
                    if land_mask[lat, lon]:
                        grid_idx = contiguous_grididx[lat, lon]
                        data_2d[t, lat, lon] = data_1d[t, grid_idx]

    return data_2d


def plot_cycling_prior_posterior_comparison(config):
    """
    Plot prior vs posterior flux comparison (3-panel: prior, post, increment).

    Creates a figure with:
    - Panel A: Monthly mean prior flux (SiB4)
    - Panel B: Monthly mean posterior flux (EnSRF combined)
    - Panel C: Analysis increment (posterior - prior)

    Parameters
    ----------
    config : dict
        Configuration dictionary with output_dir, name, input_dir
    """
    print("Plotting prior vs posterior flux comparison...")

    # Load data
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior_flux = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'prior_flux.nc'))

    # Check if combined posterior exists
    post_flux_path = os.path.join(config['output_dir'], config['name'], 'post_flux_combined.nc')
    if not os.path.exists(post_flux_path):
        print(f"  WARNING: {post_flux_path} not found. Skipping flux comparison plot.")
        return

    post_flux = xr.open_dataset(post_flux_path)

    # Compute monthly means
    prior_mean = prior_flux['NEE'].mean(dim='time')
    post_mean = post_flux['NEE'].mean(dim='time')
    increment = post_mean - prior_mean

    # Get land mask
    land_mask = grid['land'].data == 1

    # Convert to 2D for plotting
    prior_mean_2d = _grid_to_2d(prior_mean.data, grid)
    post_mean_2d = _grid_to_2d(post_mean.data, grid)
    increment_2d = _grid_to_2d(increment.data, grid)

    # Apply smoothing (convert to micromol for better visualization)
    prior_smooth = _apply_smoothing(prior_mean_2d * 1e6, land_mask, sigma=1)
    post_smooth = _apply_smoothing(post_mean_2d * 1e6, land_mask, sigma=1)
    inc_smooth = _apply_smoothing(increment_2d * 1e6, land_mask, sigma=1)

    # Create 3-panel figure with wider aspect ratio
    fig, axes = plt.subplots(1, 3, figsize=(27, 20),
                              subplot_kw={'projection': ccrs.Mercator(central_longitude=180)})

    # Common settings
    norm_flux = mpl.colors.Normalize(vmin=-2, vmax=2)
    norm_inc = mpl.colors.Normalize(vmin=-0.5, vmax=0.5)

    # Panel A: Prior
    ax = axes[0]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = axes[0].contourf(np.linspace(115, 125, prior_smooth.shape[1]),
                            np.linspace(-47, -34, prior_smooth.shape[0]),
                            prior_smooth, transform=ccrs.PlateCarree(),
                            cmap='PRGn_r', norm=norm_flux, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(A) Prior (SiB4)', fontsize=10)

    # Panel B: Posterior
    ax = axes[1]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = axes[1].contourf(np.linspace(115, 125, post_smooth.shape[1]),
                            np.linspace(-47, -34, post_smooth.shape[0]),
                            post_smooth, transform=ccrs.PlateCarree(),
                            cmap='PRGn_r', norm=norm_flux, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(B) Posterior (EnSRF)', fontsize=10)

    # Panel C: Increment
    ax = axes[2]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = axes[2].contourf(np.linspace(115, 125, inc_smooth.shape[1]),
                            np.linspace(-47, -34, inc_smooth.shape[0]),
                            inc_smooth, transform=ccrs.PlateCarree(),
                            cmap='RdBu_r', norm=norm_inc, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(C) Posterior - Prior', fontsize=10)

    plt.tight_layout()

    # Save
    plot_dir = _ensure_plot_dir(config)
    output_path = os.path.join(plot_dir, 'prior_posterior_flux_comparison.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    print(f"  Saved: {output_path}")


def plot_cycling_diagnostics_timeseries(config):
    """
    Plot cycling diagnostics time series (mean, spread, spread-skill).

    Creates a figure with:
    - Panel A: Posterior mean flux vs cycle number
    - Panel B: Posterior ensemble spread vs cycle number
    - Panel C: Normalized spread vs cycle (spread-skill requires RMSE)

    Parameters
    ----------
    config : dict
        Configuration dictionary
    """
    print("Plotting cycling diagnostics time series...")

    # Load diagnostics
    diag_path = os.path.join(config['output_dir'], config['name'], 'cycling_diagnostics.nc')
    if not os.path.exists(diag_path):
        print(f"  WARNING: {diag_path} not found. Skipping diagnostics plot.")
        return

    diagnostics = xr.open_dataset(diag_path)
    cycles = diagnostics['cycle'].values
    posterior_mean = diagnostics['posterior_mean'].values
    posterior_spread = diagnostics['posterior_spread'].values

    # Check if true flux exists (for spread-skill)
    true_flux_path = os.path.join(config['output_dir'], config['name'], 'true_flux.nc')
    has_true_flux = os.path.exists(true_flux_path)

    # Create figure
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel A: Posterior mean
    ax = axes[0]
    ax.plot(cycles, posterior_mean, 'b-', linewidth=1, label='Posterior mean')
    ax.fill_between(cycles,
                    posterior_mean - posterior_spread,
                    posterior_mean + posterior_spread,
                    alpha=0.3, color='blue', label=r'±1 spread')
    ax.set_ylabel('Flux [μmol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(A) Posterior Mean vs Cycle')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # Panel B: Posterior spread
    ax = axes[1]
    ax.plot(cycles, posterior_spread, 'b-', linewidth=1)
    ax.set_ylabel('Spread [μmol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(B) Posterior Spread vs Cycle')
    ax.grid(True, alpha=0.3)

    # Panel C: Normalized spread (spread-skill requires true flux)
    ax = axes[2]
    mean_spread = np.nanmean(posterior_spread)
    if has_true_flux:
        # Would compute spread-skill here if RMSE was tracked
        # For now, show normalized spread as placeholder
        ax.plot(cycles, posterior_spread / mean_spread, 'b-', linewidth=1)
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='Mean')
        ax.set_ylabel('Normalized Spread')
        ax.set_title('(C) Normalized Spread vs Cycle (spread-skill requires RMSE)')
    else:
        ax.plot(cycles, posterior_spread / mean_spread, 'b-', linewidth=1)
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='Mean')
        ax.set_ylabel('Normalized Spread')
        ax.set_title('(C) Normalized Spread vs Cycle')
    ax.set_xlabel('Cycle Number')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    plot_dir = _ensure_plot_dir(config)
    output_path = os.path.join(plot_dir, 'cycling_diagnostics_timeseries.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    print(f"  Saved: {output_path}")


def plot_cycling_uncertainty_reduction(config):
    """
    Plot uncertainty reduction maps (prior, post, reduction %).

    Creates a figure with:
    - Panel A: Prior uncertainty (temporal mean of NEE_unc)
    - Panel B: Posterior uncertainty (ensemble spread)
    - Panel C: Uncertainty reduction percentage

    Parameters
    ----------
    config : dict
        Configuration dictionary
    """
    print("Plotting uncertainty reduction...")

    # Load data
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior_flux = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'prior_flux.nc'))

    # Check files exist
    post_flux_path = os.path.join(config['output_dir'], config['name'], 'post_flux_combined.nc')
    if not os.path.exists(post_flux_path):
        print(f"  WARNING: {post_flux_path} not found. Skipping uncertainty plot.")
        return

    # Prior uncertainty: temporal mean of NEE_unc
    prior_unc = prior_flux['NEE_unc'].mean(dim='time').data  # (grid,)

    # Posterior uncertainty: compute from ensemble files
    import glob
    ensemble_files = sorted(glob.glob(os.path.join(
        config['output_dir'], config['name'], 'post_ensemble_cycle_*.nc')))

    if len(ensemble_files) == 0:
        print("  WARNING: No ensemble files found. Skipping uncertainty plot.")
        return

    print(f"  Processing {len(ensemble_files)} ensemble files...")

    # Initialize arrays for combining spreads
    n_grid = grid.sizes['grid']
    posterior_spread_sum = np.zeros(n_grid)
    posterior_count = np.zeros(n_grid)

    # Process each cycle
    for i, ens_file in enumerate(ensemble_files):
        if i % 20 == 0:
            print(f"    Processing cycle {i+1}/{len(ensemble_files)}...")

        ens = xr.open_dataset(ens_file)
        ens_data = ens['NEE_ensemble'].data  # (time, grid, member)
        n_time, _, n_members = ens_data.shape

        # Compute spread (std across members) for each time step
        cycle_spread = np.std(ens_data, axis=2, ddof=1)  # (time, grid)
        cycle_spread_mean = np.mean(cycle_spread, axis=0)  # (grid,)

        # Accumulate
        posterior_spread_sum += cycle_spread_mean
        posterior_count += 1

        ens.close()

    # Compute mean spread
    posterior_spread = posterior_spread_sum / posterior_count

    # Convert to 2D for plotting
    prior_unc_2d = _grid_to_2d(prior_unc, grid)
    post_spread_2d = _grid_to_2d(posterior_spread, grid)

    # Compute reduction percentage
    with np.errstate(divide='ignore', invalid='ignore'):
        reduction_pct = (prior_unc_2d - post_spread_2d) / prior_unc_2d * 100
        reduction_pct = np.clip(reduction_pct, -50, 100)

    # Create 3-panel figure with wider aspect ratio
    fig, axes = plt.subplots(1, 3, figsize=(27, 20),
                              subplot_kw={'projection': ccrs.Mercator(central_longitude=180)})

    # Panel A: Prior uncertainty
    ax = axes[0]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, prior_unc_2d.shape[1]),
                       np.linspace(-47, -34, prior_unc_2d.shape[0]),
                       prior_unc_2d * 1e6, transform=ccrs.PlateCarree(),
                       cmap='viridis', levels=20, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label='Prior Uncertainty [μmol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(A) Prior Uncertainty', fontsize=10)

    # Panel B: Posterior uncertainty
    ax = axes[1]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, post_spread_2d.shape[1]),
                       np.linspace(-47, -34, post_spread_2d.shape[0]),
                       post_spread_2d * 1e6, transform=ccrs.PlateCarree(),
                       cmap='viridis', levels=20, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label='Posterior Spread [μmol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(B) Posterior Uncertainty', fontsize=10)

    # Panel C: Uncertainty reduction
    ax = axes[2]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    norm_red = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=100)
    plot = ax.contourf(np.linspace(115, 125, reduction_pct.shape[1]),
                       np.linspace(-47, -34, reduction_pct.shape[0]),
                       reduction_pct, transform=ccrs.PlateCarree(),
                       cmap='RdBu_r', norm=norm_red, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label='Uncertainty Reduction [%]')
    ax.set_title('(C) Uncertainty Reduction', fontsize=10)

    plt.tight_layout()

    # Save
    plot_dir = _ensure_plot_dir(config)
    output_path = os.path.join(plot_dir, 'uncertainty_reduction.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    print(f"  Saved: {output_path}")


def plot_cycling_concentration_comparison(config):
    """
    Plot prior vs posterior concentration comparison at stations.

    Creates a figure with time series for each station showing:
    - Observations (dots)
    - Prior simulation (H @ prior flux)
    - Posterior simulation (H @ posterior flux)

    Parameters
    ----------
    config : dict
        Configuration dictionary
    """
    print("Plotting concentration comparison...")

    # Load required data
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))

    # Load observations
    obs_path = os.path.join(config['output_dir'], config['name'], 'observations.nc')
    if not os.path.exists(obs_path):
        print(f"  WARNING: {obs_path} not found. Skipping concentration plot.")
        return
    observations = xr.open_dataset(obs_path)

    # Load Jacobian
    jacobian_path = os.path.join(config['output_dir'], config['name'], 'jacobian.nc')
    if not os.path.exists(jacobian_path):
        print(f"  WARNING: {jacobian_path} not found. Skipping concentration plot.")
        return

    # Load Jacobian with chunking for memory efficiency
    H = xr.open_dataset(jacobian_path, chunks={'obs_time': 50, 'time': 50})

    # Load fluxes
    prior_flux = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'prior_flux.nc'))
    post_flux_path = os.path.join(config['output_dir'], config['name'], 'post_flux_combined.nc')
    if not os.path.exists(post_flux_path):
        print(f"  WARNING: {post_flux_path} not found. Skipping concentration plot.")
        return
    post_flux = xr.open_dataset(post_flux_path)

    # Get station info
    stations = list(observations['station'].values)
    n_stations = len(stations)

    print(f"  Processing {n_stations} stations...")

    # Compute prior concentration: H @ prior_flux
    # Jacobian shape: (obs_time, station, time, grid)
    # Prior flux shape: (time, grid)
    print("  Computing prior concentration...")
    prior_flux_data = prior_flux['NEE'].data

    # Get jacobian as numpy array for computation
    H_data = H['H'].data  # (obs_time, station, time, grid)

    # Reshape Jacobian for matrix multiplication
    # Need to compute: for each (obs_time, station), sum over (time, grid) of H * flux
    n_obs_time, n_station, n_time, n_grid = H_data.shape

    # Reshape Jacobian to 2D: (obs_time * station, time * grid)
    H_2d = H_data.reshape(n_obs_time * n_station, n_time * n_grid)

    # Flatten flux to 1D: (time * grid,)
    prior_flux_flat = prior_flux_data.flatten()
    post_flux_flat = post_flux['NEE'].data.flatten()

    # Compute concentrations: (obs_time * station,)
    prior_conc_flat = H_2d @ prior_flux_flat
    post_conc_flat = H_2d @ post_flux_flat

    # Reshape back to (obs_time, station)
    prior_conc = prior_conc_flat.reshape(n_obs_time, n_station)
    post_conc = post_conc_flat.reshape(n_obs_time, n_station)

    # Get observations (station, obs_time) -> need to transpose to (obs_time, station)
    obs_data = observations['dat_X'].data.T  # (obs_time, station)

    # Create figure with one subplot per station
    fig, axes = plt.subplots(n_stations, 1, figsize=(16, 5 * n_stations))
    if n_stations == 1:
        axes = [axes]

    # Create time axis (hours since start)
    time_hours = np.arange(n_obs_time)

    for i, station in enumerate(stations):
        ax = axes[i]

        # Extract data for this station
        prior_station = prior_conc[:, i]
        post_station = post_conc[:, i]
        obs_station = obs_data[:, i]

        # Plot observations
        valid_obs = ~np.isnan(obs_station)
        ax.scatter(time_hours[valid_obs], obs_station[valid_obs], c='black', s=10,
                   label='Observations', zorder=5)

        # Plot prior simulation
        ax.plot(time_hours, prior_station, 'b-', linewidth=1, label='Prior simulation', alpha=0.7)

        # Plot posterior simulation
        ax.plot(time_hours, post_station, 'g-', linewidth=1, label='Posterior simulation', alpha=0.7)

        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('CO$_2$ concentration [ppm]')
        ax.set_title(f'Station {station}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    plot_dir = _ensure_plot_dir(config)
    output_path = os.path.join(plot_dir, 'concentration_comparison.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    print(f"  Saved: {output_path}")


def plot_all_cycling(config):
    """
    Run all cycling EnSRF plotting functions.

    Calls:
    - plot_cycling_prior_posterior_comparison()
    - plot_cycling_diagnostics_timeseries()
    - plot_cycling_concentration_comparison()
    - plot_cycling_uncertainty_reduction()
    - plot_prior_post_true_comparison()

    Parameters
    ----------
    config : dict
        Configuration dictionary
    """
    print("\n#~~~~~~~~~~~~~~~ Running Cycling EnSRF Plotting ~~~~~~~~~~~~~~~#")

    try:
        plot_cycling_prior_posterior_comparison(config)
    except Exception as e:
        print(f"  ERROR in prior/posterior comparison: {e}")

    try:
        plot_cycling_diagnostics_timeseries(config)
    except Exception as e:
        print(f"  ERROR in diagnostics timeseries: {e}")

    try:
        plot_cycling_concentration_comparison(config)
    except Exception as e:
        print(f"  ERROR in concentration comparison: {e}")

    try:
        plot_cycling_uncertainty_reduction(config)
    except Exception as e:
        print(f"  ERROR in uncertainty reduction: {e}")

    try:
        plot_prior_post_true_comparison(config)
    except Exception as e:
        print(f"  ERROR in prior/post/true comparison: {e}")

    print("#~~~~~~~~~~~~~~~ Cycling Plotting Complete ~~~~~~~~~~~~~~~#\n")


def plot_prior_post_true_comparison(config):
    """
    Plot prior vs posterior vs true flux comparison (4-panel).

    Creates a figure with:
    - Panel A: Monthly mean prior flux (SiB4)
    - Panel B: Monthly mean true flux (Biome_CenW or other synth truth)
    - Panel C: Monthly mean posterior flux (EnSRF combined)
    - Panel D: Posterior - True (error)

    Parameters
    ----------
    config : dict
        Configuration dictionary with output_dir, name, input_dir
    """
    print("Plotting prior/posterior vs true flux comparison...")

    # Load data
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior_flux = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'prior_flux.nc'))

    # Check if true flux exists
    true_flux_path = os.path.join(config['output_dir'], config['name'], 'true_flux.nc')
    if not os.path.exists(true_flux_path):
        print(f"  WARNING: {true_flux_path} not found. Skipping prior/post/true comparison plot.")
        return

    true_flux = xr.open_dataset(true_flux_path)

    # Check if combined posterior exists
    post_flux_path = os.path.join(config['output_dir'], config['name'], 'post_flux_combined.nc')
    if not os.path.exists(post_flux_path):
        print(f"  WARNING: {post_flux_path} not found. Skipping prior/post/true comparison plot.")
        return

    post_flux = xr.open_dataset(post_flux_path)

    # Compute monthly means
    prior_mean = prior_flux['NEE'].mean(dim='time')
    true_mean = true_flux['NEE'].mean(dim='time')
    post_mean = post_flux['NEE'].mean(dim='time')
    error = post_mean - true_mean

    # Get land mask
    land_mask = grid['land'].data == 1

    # Convert to 2D for plotting
    prior_mean_2d = _grid_to_2d(prior_mean.data, grid)
    true_mean_2d = _grid_to_2d(true_mean.data, grid)
    post_mean_2d = _grid_to_2d(post_mean.data, grid)
    error_2d = _grid_to_2d(error.data, grid)

    # Apply smoothing (convert to micromol for better visualization)
    prior_smooth = _apply_smoothing(prior_mean_2d * 1e6, land_mask, sigma=1)
    true_smooth = _apply_smoothing(true_mean_2d * 1e6, land_mask, sigma=1)
    post_smooth = _apply_smoothing(post_mean_2d * 1e6, land_mask, sigma=1)
    error_smooth = _apply_smoothing(error_2d * 1e6, land_mask, sigma=1)

    # Create 4-panel figure (2x2) with larger size
    fig, axes = plt.subplots(2, 2, figsize=(27, 20),
                              subplot_kw={'projection': ccrs.Mercator(central_longitude=180)})

    # Common settings
    norm_flux = mpl.colors.Normalize(vmin=-2, vmax=2)
    norm_error = mpl.colors.Normalize(vmin=-0.5, vmax=0.5)

    # Panel A: Prior
    ax = axes[0, 0]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, prior_smooth.shape[1]),
                       np.linspace(-47, -34, prior_smooth.shape[0]),
                       prior_smooth, transform=ccrs.PlateCarree(),
                       cmap='PRGn_r', norm=norm_flux, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(A) Prior (SiB4)', fontsize=10)

    # Panel B: True
    ax = axes[0, 1]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, true_smooth.shape[1]),
                       np.linspace(-47, -34, true_smooth.shape[0]),
                       true_smooth, transform=ccrs.PlateCarree(),
                       cmap='PRGn_r', norm=norm_flux, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(B) True (Biome_CenW)', fontsize=10)

    # Panel C: Posterior
    ax = axes[1, 0]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, post_smooth.shape[1]),
                       np.linspace(-47, -34, post_smooth.shape[0]),
                       post_smooth, transform=ccrs.PlateCarree(),
                       cmap='PRGn_r', norm=norm_flux, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(C) Posterior (EnSRF)', fontsize=10)

    # Panel D: Error (Posterior - True)
    ax = axes[1, 1]
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([-47, -42, -37, -34])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 6, 'color': 'k'}
    gl.ylabel_style = {'size': 6, 'color': 'k'}

    plot = ax.contourf(np.linspace(115, 125, error_smooth.shape[1]),
                       np.linspace(-47, -34, error_smooth.shape[0]),
                       error_smooth, transform=ccrs.PlateCarree(),
                       cmap='RdBu_r', norm=norm_error, levels=31, extend='both')
    plt.colorbar(plot, ax=ax, shrink=0.7, label=r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax.set_title('(D) Posterior - True (Error)', fontsize=10)

    plt.tight_layout()

    # Save
    plot_dir = _ensure_plot_dir(config)
    output_path = os.path.join(plot_dir, 'prior_post_true_comparison.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    print(f"  Saved: {output_path}")


def plot_cycling_output(year, month, config):
    """
    Plot cycling EnSRF output.

    向后兼容包装器 - 调用新的 plotting 模块
    """
    from plotting import plot_all_common, plot_method_specific
    plot_all_common(config, 'cycling_enkf')
    plot_method_specific(config, 'cycling_enkf')
