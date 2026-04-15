#!/usr/bin/env python
"""
Plot 4DEnVar Grid3 Results

Generate visualization plots for 4DEnVar inversion results with grid3 67-region configuration.

Usage:
    python scripts/plot_fourdenvar_grid3_results.py <config_file>

Example:
    python scripts/plot_fourdenvar_grid3_results.py config/config_fourdenvar_grid3_all_regions_2023_08.yml
"""

import sys
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from cartopy import crs as ccrs
import seaborn as sns

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from util_funcs import read_configs


def ensure_plot_dir(config, subdir):
    """Ensure plot directory exists and return full path"""
    base_plot_dir = os.path.join(config['workflow_dir'], 'plots')
    plot_dir = os.path.join(base_plot_dir, config['name'])
    full_path = os.path.join(plot_dir, subdir)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    return full_path


def setup_map_ax(figsize=(12, 8), lat_range=(-47, -34), lon_range=(115, 125)):
    """Setup map axis with New Zealand extent"""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent([lon_range[0], lon_range[1], lat_range[0], lat_range[1]], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=0.8)
    ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5)
    return fig, ax


def get_grid3_land_mask(grid_ds):
    """Get land mask from grid3 dataset"""
    if 'land' in grid_ds:
        return grid_ds['land'].values > 0
    return np.ones_like(grid_ds['lat'].values[:, None] * grid_ds['lon'].values[None, :]) > 0


def plot_regional_flux_timeseries(config, output_path=None):
    """
    Plot regional flux time series for all 67 regions
    """
    print("  Plotting regional flux time series...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load posterior flux (should be in regional format)
    post_path = os.path.join(data_dir, 'post_flux_reg.nc')

    if not os.path.exists(post_path):
        print(f"    Skipping - posterior flux file not found")
        return

    post = xr.open_dataset(post_path)

    # Posterior should already be in regional format
    if 'grid' in post.dims:
        post_vals = post['NEE'].values * 1e6
    else:
        print("    Warning: Posterior flux not in regional format, skipping")
        post.close()
        return

    # Note: Prior flux is in lat/lon format (Biome_CenW 81x128) which doesn't
    # match the grid3 region map indices. Skip prior comparison for time series.

    # Create figure with multiple panels
    n_regions = 67
    n_cols = 4
    n_rows = (n_regions + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 3*n_rows))
    axes = axes.flatten()

    for i in range(n_regions):
        ax = axes[i]

        # Extract time series for this region
        post_ts = post_vals[:, i] if post_vals.ndim > 1 else post_vals

        # Plot posterior only
        ax.plot(range(len(post_ts)), post_ts, 'b-', alpha=0.7, label='Posterior', linewidth=0.8)
        ax.axhline(y=0, color='k', linewidth=0.3, linestyle='--')

        ax.set_title(f'Region {i}', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'regional_flux_timeseries.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    post.close()

    print(f"    Saved: {output_path}")


def plot_flux_time_series(config, output_path=None):
    """
    Plot temporal evolution of posterior, prior, and true flux
    Aggregates prior/true from Biome_CenW to grid3 regions for proper comparison
    """
    print("  Plotting flux time series...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load posterior daily regional flux
    post_path = os.path.join(data_dir, 'post_flux_reg.nc')
    if not os.path.exists(post_path):
        print(f"    Skipping - posterior flux file not found")
        return

    post_ds = xr.open_dataset(post_path)

    # Load grid3 for region mapping
    grid_path = os.path.join(config['input_dir'], 'grid/grid3_new_regions_smooth.nc')
    grid = xr.open_dataset(grid_path)
    regidx = grid['regidx'].values
    land_mask = grid['land'].values > 0
    n_regions = 67
    grid3_lat = grid['lat'].values
    grid3_lon = grid['lon'].values

    # Load prior flux (in Biome_CenW lat/lon format)
    prior_path = os.path.join(data_dir, 'prior_flux_reg.nc')
    prior_ds = xr.open_dataset(prior_path) if os.path.exists(prior_path) else None

    # Load true flux (in Biome_CenW lat/lon format)
    true_path = os.path.join(data_dir, 'true_flux_reg.nc')
    true_ds = xr.open_dataset(true_path) if os.path.exists(true_path) else None

    # Get posterior time series (248 time steps)
    if 'time' in post_ds.dims:
        post_time = post_ds['time'].values
        n_time_post = len(post_time)
        # Area-averaged posterior flux across all regions
        post_flux = post_ds['NEE'].values * 1e6  # Convert to μmol/m²/s
        post_mean = np.mean(post_flux, axis=1)  # Mean over regions for each time step

        # Aggregate prior flux to grid3 regions using interpolation
        prior_mean = None
        if prior_ds is not None and 'NEE' in prior_ds.data_vars:
            from scipy.interpolate import RegularGridInterpolator
            prior_raw = prior_ds['NEE'].values * 1e6  # (time=1008, lat=81, lon=128)
            n_time_prior = prior_raw.shape[0]
            prior_lat = prior_ds['lat'].values
            prior_lon = prior_ds['lon'].values

            # Create meshgrid for grid3 coordinates
            lat_grid, lon_grid = np.meshgrid(grid3_lat, grid3_lon, indexing='ij')
            points = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)

            # For each time step, interpolate to grid3 and aggregate to regions
            prior_reg = np.zeros((n_time_prior, n_regions))
            for t in range(n_time_prior):
                # Create interpolator for this time step
                interp_func = RegularGridInterpolator(
                    (prior_lat, prior_lon), prior_raw[t, :, :],
                    method='linear', fill_value=np.nan, bounds_error=False
                )
                # Interpolate to grid3 at all points at once
                flux_flat = interp_func(points)
                flux_on_grid3 = flux_flat.reshape((len(grid3_lat), len(grid3_lon)))
                # Aggregate to regions
                for r in range(n_regions):
                    region_vals = flux_on_grid3[(regidx == r) & land_mask]
                    if len(region_vals) > 0:
                        prior_reg[t, r] = np.mean(region_vals)
            prior_mean = np.mean(prior_reg, axis=1)  # Mean over regions

        # Aggregate true flux to grid3 regions
        true_mean = None
        if true_ds is not None and 'NEE' in true_ds.data_vars:
            from scipy.interpolate import RegularGridInterpolator
            true_raw = true_ds['NEE'].values * 1e6  # (time=1008, lat=81, lon=128)
            n_time_true = true_raw.shape[0]
            true_lat = true_ds['lat'].values
            true_lon = true_ds['lon'].values

            lat_grid, lon_grid = np.meshgrid(grid3_lat, grid3_lon, indexing='ij')
            points = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)

            true_reg = np.zeros((n_time_true, n_regions))
            for t in range(n_time_true):
                interp_func = RegularGridInterpolator(
                    (true_lat, true_lon), true_raw[t, :, :],
                    method='linear', fill_value=np.nan, bounds_error=False
                )
                flux_flat = interp_func(points)
                flux_on_grid3 = flux_flat.reshape((len(grid3_lat), len(grid3_lon)))
                for r in range(n_regions):
                    region_vals = flux_on_grid3[(regidx == r) & land_mask]
                    if len(region_vals) > 0:
                        true_reg[t, r] = np.mean(region_vals)
            true_mean = np.mean(true_reg, axis=1)

        # Create figure with time series comparison
        fig, ax = plt.subplots(figsize=(14, 6))

        # Convert time to hours for plotting
        hours_post = np.arange(n_time_post)
        hours_prior = np.linspace(0, n_time_post, len(prior_mean)) if prior_mean is not None else None
        hours_true = np.linspace(0, n_time_post, len(true_mean)) if true_mean is not None else None

        ax.plot(hours_post, post_mean, 'b-', linewidth=1.5, label='Posterior', alpha=0.8)
        if prior_mean is not None:
            ax.plot(hours_prior, prior_mean, 'r--', linewidth=1.5, label='Prior', alpha=0.7)
        if true_mean is not None:
            ax.plot(hours_true, true_mean, 'g--', linewidth=1.5, label='True', alpha=0.7)

        ax.axhline(y=0, color='k', linewidth=0.5, linestyle=':', alpha=0.5)
        ax.set_xlabel('Time (hours in August 2023)', fontsize=12)
        ax.set_ylabel(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=12)
        ax.set_title('Temporal Evolution of Area-Averaged CO2 Flux (August 2023)', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path is None:
            output_path = ensure_plot_dir(config, 'flux_timeseries.png')

        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()

        if true_ds:
            true_ds.close()
        if prior_ds:
            prior_ds.close()
        post_ds.close()
        grid.close()

        print(f"    Saved: {output_path}")
    else:
        print("    Skipping - no time dimension in posterior flux")
        post_ds.close()


def aggregate_flux_to_regions(flux_raw, grid3_ds, n_regions):
    """
    Aggregate prior/true flux from Biome_CenW (81×128) to grid3 (67 regions)

    Args:
        flux_raw: xarray Dataset with NEE variable (time, lat=81, lon=128)
        grid3_ds: xarray Dataset with lat, lon, regidx, land variables
        n_regions: number of regions

    Returns:
        flux_reg: regional flux (time, n_regions)
    """
    from scipy.interpolate import RegularGridInterpolator

    prior_lat = flux_raw['lat'].values
    prior_lon = flux_raw['lon'].values
    grid3_lat = grid3_ds['lat'].values
    grid3_lon = grid3_ds['lon'].values
    regidx = grid3_ds['regidx'].values
    land_mask = grid3_ds['land'].values > 0

    n_time = flux_raw.sizes['time']
    flux_reg = np.zeros((n_time, n_regions))

    # Create interpolation grid
    lat_grid, lon_grid = np.meshgrid(grid3_lat, grid3_lon, indexing='ij')
    points = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)

    for t in range(n_time):
        # Interpolate to grid3
        interp_func = RegularGridInterpolator(
            (prior_lat, prior_lon), flux_raw['NEE'].values[t, :, :],
            method='linear', fill_value=np.nan, bounds_error=False
        )
        flux_flat = interp_func(points)
        flux_on_grid3 = flux_flat.reshape((len(grid3_lat), len(grid3_lon)))

        # Aggregate by region (simple mean)
        for r in range(n_regions):
            region_vals = flux_on_grid3[(regidx == r) & land_mask]
            if len(region_vals) > 0:
                flux_reg[t, r] = np.mean(region_vals)

    return flux_reg


def plot_concentration_time_series(config, output_path=None):
    """
    Plot CO2 concentration time series from flux and observations
    """
    print("  Plotting concentration time series...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load Jacobian matrix
    jac_path = os.path.join(config['input_dir'], 'jacobian/jacobian_grid3_2023_08.nc')
    if not os.path.exists(jac_path):
        print(f"    Skipping - Jacobian file not found")
        return

    H_ds = xr.open_dataset(jac_path)
    H = H_ds['H'].values  # (obs_time, station, time, grid)
    obs_times = H_ds['obs_time'].values

    # Load flux data
    post_path = os.path.join(data_dir, 'post_flux_reg.nc')
    prior_path = os.path.join(data_dir, 'prior_flux_reg.nc')
    true_path = os.path.join(data_dir, 'true_flux_reg.nc')

    post_ds = xr.open_dataset(post_path) if os.path.exists(post_path) else None
    prior_ds = xr.open_dataset(prior_path) if os.path.exists(prior_path) else None
    true_ds = xr.open_dataset(true_path) if os.path.exists(true_path) else None

    # Load grid3 for flux aggregation
    grid_path = os.path.join(config['input_dir'], 'grid/grid3_new_regions_smooth.nc')
    grid3_ds = xr.open_dataset(grid_path)
    n_regions = config.get('n_regions', 67)

    # Calculate concentration = H * flux
    # H: (obs_time=248, station=2, time=6, grid=67)
    # flux: (time=248, grid=67) for posterior

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    for sta_idx, station in enumerate(['YC', 'HXW']):
        ax = axes[sta_idx]

        # Get H for this station
        H_sta = H[:, sta_idx, :, :]  # (obs_time, time, grid)

        # Calculate concentration for each flux type
        if post_ds is not None and 'NEE' in post_ds.data_vars:
            post_flux = post_ds['NEE'].values  # (time, grid)
            # Convolve H with flux: sum over time and grid dimensions
            post_conc = np.zeros(H_sta.shape[0])
            for t in range(H_sta.shape[0]):
                # H[t] shape: (6, 67), post_flux shape: (248, 67)
                # Need to match time offsets
                for to in range(H_sta.shape[1]):  # time offsets (6)
                    flux_idx = max(0, t - to)
                    if flux_idx < post_flux.shape[0]:
                        post_conc[t] += np.sum(H_sta[t, to, :] * post_flux[flux_idx, :])
            # H is in units of ppm/(mol/m2/s), flux in mol/m2/s
            # Result is in ppm
        else:
            post_conc = None

        # Prior: use exact H*F convolution with regional aggregation
        if prior_ds is not None and 'NEE' in prior_ds.data_vars:
            # Aggregate flux from Biome_CenW to grid3 regions
            prior_flux_reg = aggregate_flux_to_regions(prior_ds, grid3_ds, n_regions)

            # Calculate concentration: conc[t] = sum(to) sum(grid) H[t,to,grid] * flux[t-to,grid]
            prior_conc = np.zeros(H_sta.shape[0])
            for t in range(H_sta.shape[0]):
                for to in range(H_sta.shape[1]):  # 6 time offsets
                    flux_idx = max(0, t - to)
                    if flux_idx < prior_flux_reg.shape[0]:
                        prior_conc[t] += np.sum(H_sta[t, to, :] * prior_flux_reg[flux_idx, :])
        else:
            prior_conc = None

        # True: use exact H*F convolution with regional aggregation
        if true_ds is not None and 'NEE' in true_ds.data_vars:
            # Aggregate flux from Biome_CenW to grid3 regions
            true_flux_reg = aggregate_flux_to_regions(true_ds, grid3_ds, n_regions)

            # Calculate concentration: conc[t] = sum(to) sum(grid) H[t,to,grid] * flux[t-to,grid]
            true_conc = np.zeros(H_sta.shape[0])
            for t in range(H_sta.shape[0]):
                for to in range(H_sta.shape[1]):  # 6 time offsets
                    flux_idx = max(0, t - to)
                    if flux_idx < true_flux_reg.shape[0]:
                        true_conc[t] += np.sum(H_sta[t, to, :] * true_flux_reg[flux_idx, :])
        else:
            true_conc = None

        # Try to load observations
        # Check for obs data in cycle directories
        obs_conc = None
        for cycle in range(1, 5):
            cycle_dir = os.path.join(data_dir, f'cycle_{cycle:03d}')
            diag_path = os.path.join(cycle_dir, 'diagnostics.nc')
            if os.path.exists(diag_path):
                try:
                    diag = xr.open_dataset(diag_path)
                    if 'y_obs' in diag.data_vars:
                        obs_conc = diag['y_obs'].values
                        break
                except:
                    pass

        # Plot
        x = np.arange(H_sta.shape[0])
        if post_conc is not None:
            ax.plot(x, post_conc, 'b-', linewidth=1, label='Posterior', alpha=0.7)
        if prior_conc is not None and not np.all(prior_conc == 0):
            ax.axhline(y=np.mean(prior_conc), color='r', linestyle='--', linewidth=1.5, label=f'Prior', alpha=0.7)
        if true_conc is not None and not np.all(true_conc == 0):
            ax.axhline(y=np.mean(true_conc), color='g', linestyle='--', linewidth=1.5, label=f'True', alpha=0.7)
        if obs_conc is not None:
            ax.plot(x[:len(obs_conc)], obs_conc, 'ko', markersize=3, label='Observations', alpha=0.5)

        ax.set_xlabel('Observation Index', fontsize=12)
        ax.set_ylabel('CO2 Concentration (ppm)', fontsize=12)
        ax.set_title(f'Station {station}: CO2 Concentration Time Series', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'concentration_timeseries.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

    if H_ds:
        H_ds.close()
    if post_ds:
        post_ds.close()
    if prior_ds:
        prior_ds.close()
    if true_ds:
        true_ds.close()
    grid3_ds.close()

    print(f"    Saved: {output_path}")


def plot_regional_flux_bar_chart(config, output_path=None):
    """
    Plot monthly mean regional flux comparison (prior vs posterior)
    Note: Prior flux is in original lat/lon format, so we only plot posterior
    """
    print("  Plotting regional flux bar chart...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load monthly regional flux data
    post_path = os.path.join(data_dir, 'post_flux_monthly_reg.nc')

    if not os.path.exists(post_path):
        print(f"    Skipping - monthly posterior flux file not found")
        return

    post = xr.open_dataset(post_path)

    # Posterior should already be in regional format
    if 'grid' in post.dims:
        post_vals = post['NEE'].values * 1e6
        if post_vals.ndim > 0:
            post_vals = post_vals.flatten()
    else:
        print("    Warning: Posterior flux not in regional format")
        post.close()
        return

    # Create figure - posterior only
    n_regions = len(post_vals)
    fig, ax = plt.subplots(figsize=(16, 10))

    x = np.arange(n_regions)

    ax.bar(x, post_vals, 0.6, label='Posterior', color='steelblue', alpha=0.8)

    ax.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    ax.set_xlabel('Region', fontsize=12)
    ax.set_ylabel(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=12)
    ax.set_title('Monthly Mean Regional Posterior Flux (August 2023)', fontsize=14)
    ax.set_xticks(x[::5])
    ax.set_xticklabels([f'{i}' for i in range(0, n_regions, 5)], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'regional_flux_comparison.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    post.close()

    print(f"    Saved: {output_path}")


def plot_flux_map_distributed(config, output_path=None):
    """
    Plot spatial distribution of monthly mean flux using distributed grid
    """
    print("  Plotting distributed flux maps...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load distributed posterior flux
    post_dist_path = os.path.join(data_dir, 'post_flux_combined_distributed.nc')

    if not os.path.exists(post_dist_path):
        print(f"    Skipping - distributed flux file not found: {post_dist_path}")
        return

    # Load grid3 for coordinates
    grid_path = os.path.join(config['input_dir'], 'grid/grid3_new_regions_smooth.nc')
    grid = xr.open_dataset(grid_path)

    # Load distributed posterior
    post_dist = xr.open_dataset(post_dist_path)

    # Calculate monthly mean
    if 'time' in post_dist.dims:
        post_monthly = post_dist['NEE'].mean(dim='time').values * 1e6
    else:
        post_monthly = post_dist['NEE'].values * 1e6

    # Reshape to 2D grid
    n_lat = len(grid['lat'])
    n_lon = len(grid['lon'])
    n_grids = n_lat * n_lon

    # Create 2D array
    flux_2d = np.full((n_lat, n_lon), np.nan)
    land_mask = grid['land'].values if 'land' in grid else np.ones_like(grid['regidx'])

    # Map 1D posterior to 2D grid
    # Use ravel() instead of flatten() - flatten() returns a copy, ravel() returns a view
    land_indices = np.where(land_mask.ravel() > 0)[0]
    if len(land_indices) <= len(post_monthly):
        flux_2d.ravel()[land_indices] = post_monthly

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': ccrs.PlateCarree()})
    # Set extent to match grid3 coverage (China region: 27.5-33.5°N, 116-123°E)
    ax.set_extent([115, 124, 27, 34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=0.8)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    # Create contour plot
    norm = mpl.colors.Normalize(vmin=-2, vmax=2)
    im = ax.contourf(grid['lon'].values, grid['lat'].values, flux_2d,
                     transform=ccrs.PlateCarree(), cmap='PRGn_r',
                     norm=norm, levels=31, extend='both')

    cbar = plt.colorbar(im, ax=ax, shrink=0.7, extend='both')
    cbar.set_label(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=12)
    ax.set_title('Posterior Flux (Monthly Mean, August 2023)', fontsize=14)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'flux_maps/posterior_flux_monthly_map.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    grid.close()
    post_dist.close()

    print(f"    Saved: {output_path}")


def plot_flux_comparison_map(config, output_path=None):
    """
    Plot spatial comparison of posterior vs true flux (OSSE only)
    """
    print("  Plotting posterior vs true flux comparison map...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load true flux (OSSE only)
    true_path = os.path.join(data_dir, 'true_flux_monthly_reg.nc')
    if not os.path.exists(true_path):
        print(f"    Skipping - true flux file not found (not OSSE mode)")
        return

    # Load grid3 for coordinates
    grid_path = os.path.join(config['input_dir'], 'grid/grid3_new_regions_smooth.nc')
    grid = xr.open_dataset(grid_path)

    # Load true and posterior flux
    true_ds = xr.open_dataset(true_path)
    post_path = os.path.join(data_dir, 'post_flux_monthly_reg.nc')
    post_ds = xr.open_dataset(post_path)

    # Check true flux format - could be lat/lon (Biome_CenW) or regional
    true_dims = true_ds['NEE'].dims
    has_lat_lon = 'lat' in true_dims and 'lon' in true_dims

    # Calculate monthly mean
    if 'time' in true_dims:
        true_monthly = true_ds['NEE'].mean(dim='time').values * 1e6
    else:
        true_monthly = true_ds['NEE'].values * 1e6

    if 'grid' in post_ds.dims:
        post_monthly = post_ds['NEE'].values * 1e6
    elif 'time' in post_ds.dims:
        post_monthly = post_ds['NEE'].mean(dim='time').values * 1e6
    else:
        post_monthly = post_ds['NEE'].values * 1e6

    # Reshape to 2D grid
    n_lat = len(grid['lat'])
    n_lon = len(grid['lon'])
    land_mask = grid['land'].values if 'land' in grid else np.ones_like(grid['regidx'])

    if has_lat_lon:
        # True flux is in Biome_CenW format (81x128), need to regrid to grid3 (171x198)
        true_lat = true_ds['lat'].values
        true_lon = true_ds['lon'].values

        # Create 2D array for true flux on grid3 using RegularGridInterpolator
        from scipy.interpolate import RegularGridInterpolator

        # Create interpolation function for regular grid data
        # true_monthly shape is (lat, lon)
        if true_monthly.ndim == 2:
            # RegularGridInterpolator expects function f(x, y) where x, y are coordinate arrays
            interp_func = RegularGridInterpolator(
                (true_lat, true_lon), true_monthly,
                method='linear', fill_value=np.nan, bounds_error=False
            )
            # Create meshgrid of target coordinates
            lat_grid, lon_grid = np.meshgrid(grid['lat'].values, grid['lon'].values, indexing='ij')
            points = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)
            # Interpolate at all grid3 points at once
            true_2d_flat = interp_func(points)
            true_2d = true_2d_flat.reshape((n_lat, n_lon))
        else:
            print(f"    Warning: Unexpected true flux shape: {true_monthly.shape}")
            true_2d = np.full((n_lat, n_lon), np.nan)

        # Apply land mask
        true_2d = np.where(land_mask > 0, true_2d, np.nan)
    else:
        # True flux is already in regional format
        def map_to_grid(data_1d):
            flux_2d = np.full((n_lat, n_lon), np.nan)
            land_indices = np.where(land_mask.ravel() > 0)[0]
            if len(land_indices) <= len(data_1d):
                flux_2d.ravel()[land_indices] = data_1d[:len(land_indices)]
            return flux_2d
        true_2d = map_to_grid(true_monthly)

    # Map posterior to 2D grid (regional format - use regidx to map regions to grid cells)
    def map_regional_to_grid(data_1d, regidx, land_mask):
        """Map regional data to 2D grid using region index"""
        flux_2d = np.full((n_lat, n_lon), np.nan)
        # For each grid cell, assign the regional value based on regidx
        for i in range(n_lat):
            for j in range(n_lon):
                region_id = int(regidx[i, j])
                if land_mask[i, j] > 0 and region_id < len(data_1d):
                    flux_2d[i, j] = data_1d[region_id]
        return flux_2d

    post_2d = map_regional_to_grid(post_monthly, grid['regidx'].values, land_mask)
    diff_2d = post_2d - true_2d

    # Create figure with 3 panels - use consistent color scales
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    # Calculate global min/max for consistent color scale
    all_vals = np.concatenate([post_2d[~np.isnan(post_2d)].ravel(),
                               true_2d[~np.isnan(true_2d)].ravel()])
    global_min = np.percentile(all_vals, 5)
    global_max = np.percentile(all_vals, 95)

    # Panel 1: Posterior flux
    ax1 = axes[0]
    ax1.set_extent([115, 124, 27, 34], crs=ccrs.PlateCarree())
    ax1.coastlines(resolution='10m', linewidth=0.8)
    norm1 = mpl.colors.Normalize(vmin=global_min, vmax=global_max)
    im1 = ax1.contourf(grid['lon'].values, grid['lat'].values, post_2d,
                       transform=ccrs.PlateCarree(), cmap='PRGn_r',
                       norm=norm1, levels=31, extend='both')
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax1.set_title('Posterior Flux')
    ax1.gridlines(draw_labels=False, linewidth=0.5, color='gray', alpha=0.5)

    # Panel 2: True flux
    ax2 = axes[1]
    ax2.set_extent([115, 124, 27, 34], crs=ccrs.PlateCarree())
    ax2.coastlines(resolution='10m', linewidth=0.8)
    im2 = ax2.contourf(grid['lon'].values, grid['lat'].values, true_2d,
                       transform=ccrs.PlateCarree(), cmap='PRGn_r',
                       norm=norm1, levels=31, extend='both')
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax2.set_title('True Flux (OSSE)')
    ax2.gridlines(draw_labels=False, linewidth=0.5, color='gray', alpha=0.5)

    # Panel 3: Difference (Posterior - True)
    ax3 = axes[2]
    ax3.set_extent([115, 124, 27, 34], crs=ccrs.PlateCarree())
    ax3.coastlines(resolution='10m', linewidth=0.8)
    diff_max = max(np.nanmax(diff_2d), -np.nanmin(diff_2d))
    norm3 = mpl.colors.Normalize(vmin=-diff_max, vmax=diff_max)
    im3 = ax3.contourf(grid['lon'].values, grid['lat'].values, diff_2d,
                       transform=ccrs.PlateCarree(), cmap='RdBu_r',
                       norm=norm3, levels=21, extend='both')
    cbar3 = plt.colorbar(im3, ax=ax3, shrink=0.8)
    cbar3.set_label(r'CO$_2$ Flux Difference [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax3.set_title('Difference (Posterior - True)')
    ax3.gridlines(draw_labels=False, linewidth=0.5, color='gray', alpha=0.5)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'flux_maps/posterior_vs_true_comparison.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    grid.close()
    true_ds.close()
    post_ds.close()

    print(f"    Saved: {output_path}")


def plot_uncertainty_reduction_map(config, output_path=None):
    """
    Plot spatial uncertainty reduction (prior vs posterior variance)
    """
    print("  Plotting uncertainty reduction map...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load grid3 for coordinates
    grid_path = os.path.join(config['input_dir'], 'grid/grid3_new_regions_smooth.nc')
    grid = xr.open_dataset(grid_path)

    # For cycling 4DEnVar, use flux variance as proxy for uncertainty
    # Load posterior flux time series and compute variance
    post_path = os.path.join(data_dir, 'post_flux_combined_distributed.nc')
    if not os.path.exists(post_path):
        print(f"    Skipping - posterior flux file not found")
        return

    post_ds = xr.open_dataset(post_path)

    # Compute temporal variance as uncertainty proxy
    if 'time' in post_ds.dims:
        post_var = post_ds['NEE'].var(dim='time').values * 1e12  # Scale for readability
    else:
        print(f"    Skipping - no time dimension for variance calculation")
        grid.close()
        post_ds.close()
        return

    # For prior variance, use prior flux time series
    prior_path = os.path.join(data_dir, 'prior_flux_reg.nc')
    if os.path.exists(prior_path):
        prior_ds = xr.open_dataset(prior_path)
        if 'time' in prior_ds.dims:
            prior_var = prior_ds['NEE'].var(dim='time').values * 1e12
        else:
            prior_var = None
        prior_ds.close()
    else:
        prior_var = None

    # Reshape to 2D grid
    n_lat = len(grid['lat'])
    n_lon = len(grid['lon'])
    land_mask = grid['land'].values if 'land' in grid else np.ones_like(grid['regidx'])

    def map_to_grid(data_1d):
        flux_2d = np.full((n_lat, n_lon), np.nan)
        land_indices = np.where(land_mask.ravel() > 0)[0]
        if len(land_indices) <= len(data_1d):
            flux_2d.ravel()[land_indices] = data_1d[:len(land_indices)]
        return flux_2d

    post_var_2d = map_to_grid(post_var)

    if prior_var is not None:
        prior_var_2d = map_to_grid(prior_var)
        # Uncertainty reduction = (prior_var - post_var) / prior_var * 100
        with np.errstate(invalid='ignore', divide='ignore'):
            reduction = np.where(prior_var_2d > 0,
                                (prior_var_2d - post_var_2d) / prior_var_2d * 100,
                                np.nan)
    else:
        # Just show posterior variance
        reduction = post_var_2d

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([115, 124, 27, 34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=0.8)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    if prior_var is not None:
        # Plot uncertainty reduction percentage
        norm = mpl.colors.Normalize(vmin=0, vmax=100)
        im = ax.contourf(grid['lon'].values, grid['lat'].values, reduction,
                         transform=ccrs.PlateCarree(), cmap='YlGn',
                         norm=norm, levels=21, extend='both')
        cbar = plt.colorbar(im, ax=ax, shrink=0.7)
        cbar.set_label('Uncertainty Reduction [%]')
        ax.set_title('Posterior Uncertainty Reduction vs Prior')
    else:
        # Plot posterior variance
        im = ax.contourf(grid['lon'].values, grid['lat'].values, post_var_2d,
                         transform=ccrs.PlateCarree(), cmap='YlOrRd',
                         levels=21, extend='both')
        cbar = plt.colorbar(im, ax=ax, shrink=0.7)
        cbar.set_label(r'Posterior Variance [($\mu$mol m$^{-2}$ s$^{-1}$)$^2$]')
        ax.set_title('Posterior Flux Temporal Variance')

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'flux_maps/uncertainty_reduction.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    grid.close()
    post_ds.close()

    print(f"    Saved: {output_path}")


def plot_observation_fit(config, output_path=None):
    """
    Plot observation fit (prior vs posterior vs observations)
    """
    print("  Plotting observation fit...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Try to find diagnostics files - check for yobs_ypost file
    cycle_001_dir = os.path.join(data_dir, 'cycle_001')
    diag_path = os.path.join(cycle_001_dir, 'diagnostics.nc')
    yobs_path = os.path.join(cycle_001_dir, 'yobs_ypost.nc')

    # Try to load observation fit data
    diag_data = None
    if os.path.exists(yobs_path):
        diag_data = xr.open_dataset(yobs_path)
        print(f"    Loaded {yobs_path}")
    elif os.path.exists(diag_path):
        diag_data = xr.open_dataset(diag_path)
        print(f"    Loaded {diag_path}")
    else:
        print(f"    Skipping - diagnostics file not found")
        return

    # Check what variables are available
    has_obs = 'y_obs' in diag_data.data_vars or 'yobs' in diag_data.data_vars
    has_prior = 'y_prior' in diag_data.data_vars or 'yprior' in diag_data.data_vars
    has_post = 'y_posterior' in diag_data.data_vars or 'ypost' in diag_data.data_vars

    if not has_obs and not has_prior and not has_post:
        # Check for J_history as alternative
        if 'J_history' in diag_data.data_vars:
            print(f"    No observation fit data, plotting cost function history instead")
            fig, ax = plt.subplots(figsize=(12, 6))
            J_hist = diag_data['J_history'].values
            ax.plot(range(len(J_hist)), J_hist, 'bo-', markersize=3, alpha=0.7)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Cost Function (J)')
            ax.set_title('Cost Function History (Cycle 1)')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            if output_path is None:
                output_path = ensure_plot_dir(config, 'diagnostics/observation_fit.png')
            plt.savefig(output_path, bbox_inches='tight', dpi=300)
            plt.close()
            diag_data.close()
            print(f"    Saved: {output_path}")
            return
        else:
            print(f"    Skipping - no observation fit data in diagnostics")
            return

    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Plot 1: Observation time series
    ax1 = axes[0]
    obs_var = 'y_obs' if 'y_obs' in diag_data.data_vars else 'yobs'
    prior_var = 'y_prior' if 'y_prior' in diag_data.data_vars else 'yprior'
    post_var = 'y_posterior' if 'y_posterior' in diag_data.data_vars else 'ypost'

    n_obs = len(diag_data[obs_var]) if has_obs else len(diag_data[post_var]) if has_post else 0

    if n_obs > 0:
        x = range(n_obs)
        if has_obs:
            ax1.plot(x, diag_data[obs_var].values, 'ko', markersize=3, label='Observations', alpha=0.5)
        if has_prior:
            ax1.plot(x, diag_data[prior_var].values, 'r-', alpha=0.7, label='Prior', linewidth=1)
        if has_post:
            ax1.plot(x, diag_data[post_var].values, 'b-', alpha=0.7, label='Posterior', linewidth=1)

        ax1.set_xlabel('Observation Index')
        ax1.set_ylabel('CO2 Concentration (ppm)')
        ax1.set_title('Observation Fit: Cycle 1')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # Plot 2: Residual histogram
    ax2 = axes[1]
    if has_obs and has_post:
        residuals = diag_data[obs_var].values - diag_data[post_var].values
        ax2.hist(residuals, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Perfect fit')
        ax2.set_xlabel('Residual (Obs - Posterior) [ppm]')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Posterior Residual Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    elif has_post:
        # Plot posterior distribution only
        post_vals = diag_data[post_var].values
        ax2.hist(post_vals, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax2.axvline(x=post_vals.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {post_vals.mean():.4f}')
        ax2.set_xlabel('CO2 Concentration (ppm)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Posterior Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'diagnostics/observation_fit.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    diag_data.close()

    print(f"    Saved: {output_path}")


def plot_cost_function_convergence(config, output_path=None):
    """
    Plot cost function convergence for each cycle
    """
    print("  Plotting cost function convergence...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Collect cost function values from all cycles
    n_cycles = 42
    J_initial = []
    J_final = []

    for cycle in range(1, n_cycles + 1):
        cycle_dir = os.path.join(data_dir, f'cycle_{cycle:03d}')
        diag_path = os.path.join(cycle_dir, 'diagnostics.nc')

        if os.path.exists(diag_path):
            try:
                diag = xr.open_dataset(diag_path)
                # Try to get cost function values
                if 'J_initial' in diag.attrs:
                    J_initial.append(diag.attrs['J_initial'])
                if 'J_final' in diag.attrs:
                    J_final.append(diag.attrs['J_final'])
                diag.close()
            except:
                pass

    if len(J_initial) == 0:
        print(f"    Skipping - no cost function data found")
        return

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(1, len(J_initial) + 1)
    ax.plot(x, J_initial, 'ro-', label='J Initial', markersize=4, alpha=0.7)
    ax.plot(x, J_final, 'bo-', label='J Final', markersize=4, alpha=0.7)

    ax.set_xlabel('Cycle')
    ax.set_ylabel('Cost Function Value (J)')
    ax.set_title('Cost Function Convergence (4DEnVar)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'diagnostics/cost_function_convergence.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"    Saved: {output_path}")


def plot_summary_dashboard(config, output_path=None):
    """
    Create a summary dashboard with key results
    """
    print("  Creating summary dashboard...")

    data_dir = os.path.join(config['output_dir'], config['name'])

    # Load posterior flux
    post_reg_path = os.path.join(data_dir, 'post_flux_monthly_reg.nc')

    if not os.path.exists(post_reg_path):
        print(f"    Skipping - posterior flux file not found")
        return

    post = xr.open_dataset(post_reg_path)

    # Handle posterior flux
    if 'grid' in post.dims:
        post_vals = post['NEE'].values * 1e6
        if post_vals.ndim > 1 and 'time' in post.dims:
            post_vals = np.mean(post_vals, axis=0)
    else:
        post_vals = np.zeros(67)

    # Note: Prior flux is in lat/lon format (Biome_CenW 81x128) which doesn't
    # match grid3 region map indices. Dashboard shows posterior only.

    # Create dashboard
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, figure=fig)

    # Panel 1: Regional posterior flux (bar chart)
    ax1 = fig.add_subplot(gs[0, 0])

    x = np.arange(len(post_vals))
    ax1.bar(x, post_vals, 0.8, label='Posterior', color='steelblue', alpha=0.7)
    ax1.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    ax1.set_xlabel('Region')
    ax1.set_ylabel(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax1.set_title('Monthly Mean Posterior Flux')
    ax1.legend()

    # Panel 2: Posterior flux histogram
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(post_vals, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=post_vals.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {post_vals.mean():.3f}')
    ax2.set_xlabel('Posterior Flux')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Posterior Flux Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Panel 3: Posterior flux by region index
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(range(len(post_vals)), post_vals, 'bo-', markersize=3, alpha=0.7)
    ax3.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    ax3.axhline(y=post_vals.mean(), color='r', linewidth=1, linestyle='--', label=f'Mean: {post_vals.mean():.3f}')
    ax3.set_xlabel('Region')
    ax3.set_ylabel(r'CO$_2$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
    ax3.set_title('Posterior Flux by Region')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Panel 4: Summary statistics
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')

    stats_text = f"""
    4DEnVar Inversion Summary
    =========================

    Configuration: Grid3 67 Regions
    Period: August 2023
    Cycles: 42

    Posterior Flux Statistics:
    --------------------------
    Mean: {post_vals.mean():.4f}
    Std:  {post_vals.std():.4f}
    Max:  {post_vals.max():.4f}
    Min:  {post_vals.min():.4f}

    Note: Prior flux in original Biome_CenW
    format (81x128 lat/lon). Posterior flux
    aggregated to 67 grid3 regions.
    """
    ax4.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
             verticalalignment='center', transform=ax4.transAxes)

    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, 'summary_dashboard.png')

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    post.close()

    print(f"    Saved: {output_path}")


def plot_all(config):
    """
    Generate all plots for 4DEnVar grid3 results
    """
    print("\n" + "="*60)
    print("4DEnVar Grid3 Results - Plotting")
    print("="*60)

    # Ensure plot directory exists
    plot_dir = os.path.join(config['workflow_dir'], 'plots', config['name'])
    os.makedirs(plot_dir, exist_ok=True)
    print(f"\nPlot directory: {plot_dir}")

    # Generate plots
    print("\nGenerating plots...")

    # Regional flux plots
    plot_regional_flux_timeseries(config)
    plot_regional_flux_bar_chart(config)
    plot_flux_time_series(config)

    # Spatial distribution
    plot_flux_map_distributed(config)
    plot_flux_comparison_map(config)
    plot_uncertainty_reduction_map(config)

    # Diagnostics
    plot_observation_fit(config)
    plot_cost_function_convergence(config)
    plot_concentration_time_series(config)

    # Summary
    plot_summary_dashboard(config)

    # Validation
    validate_plots(config)

    print("\n" + "="*60)
    print("Plotting complete!")
    print("="*60)


def validate_plots(config):
    """
    Validate generated plots to ensure they contain valid data
    """
    print("\n  Validating plots...")

    plot_dir = os.path.join(config['workflow_dir'], 'plots', config['name'])

    # Check that plot files exist and are non-empty
    expected_plots = [
        'regional_flux_timeseries.png',
        'regional_flux_comparison.png',
        'flux_timeseries.png',
        'flux_maps/posterior_flux_monthly_map.png',
        'flux_maps/posterior_vs_true_comparison.png',
        'flux_maps/uncertainty_reduction.png',
        'diagnostics/observation_fit.png',
        'summary_dashboard.png',
    ]

    all_valid = True
    for plot_file in expected_plots:
        plot_path = os.path.join(plot_dir, plot_file)
        if os.path.exists(plot_path):
            file_size = os.path.getsize(plot_path)
            if file_size > 10000:  # At least 10KB
                print(f"    [OK] {plot_file} ({file_size/1024:.1f} KB)")
            else:
                print(f"    [WARN] {plot_file} - File too small ({file_size} bytes), may be empty")
                all_valid = False
        else:
            print(f"    [MISSING] {plot_file} - File not found")
            all_valid = False

    # Validate flux data
    data_dir = os.path.join(config['output_dir'], config['name'])
    post_path = os.path.join(data_dir, 'post_flux_reg.nc')
    if os.path.exists(post_path):
        post = xr.open_dataset(post_path)
        if 'NEE' in post.data_vars:
            vals = post['NEE'].values
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                mean_flux = vals.mean()
                std_flux = vals.std()
                print(f"\n  Posterior flux validation:")
                print(f"    Mean: {mean_flux * 1e6:.6f} umol/m2/s")
                print(f"    Std:  {std_flux * 1e6:.6f} umol/m2/s")
                print(f"    Range: [{vals.min() * 1e6:.6f}, {vals.max() * 1e6:.6f}]")

                # Check for reasonable values (flag if suspicious)
                if np.abs(mean_flux) > 1e-3:  # > 1000 umol/m²/s is suspicious
                    print(f"    [WARN] Mean flux seems unusually large")
                if std_flux < 1e-10:  # Near-zero variance is suspicious
                    print(f"    [WARN] Flux variance is near zero")
            post.close()

    if all_valid:
        print("\n  All plots validated successfully!")
    else:
        print("\n  [WARN] Some plots may have issues - please check above messages")


def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_fourdenvar_grid3_results.py <config_file>")
        print("\nExample:")
        print("  python plot_fourdenvar_grid3_results.py config/config_fourdenvar_grid3_all_regions_2023_08.yml")
        sys.exit(1)

    config_path = sys.argv[1]

    # Load configuration
    print(f"Loading configuration: {config_path}")
    config = read_configs(config_path)

    # Generate all plots
    plot_all(config)


if __name__ == '__main__':
    main()
