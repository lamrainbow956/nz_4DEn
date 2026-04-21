"""
空间分布图模块

生成先验/后验通量、分析增量、不确定性减少的地图
"""

import numpy as np
import os
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
from cartopy import crs as ccrs

from .base import setup_map_ax, apply_smoothing, ensure_plot_dir, get_land_mask


def plot_prior_flux_monthly(config, output_path=None):
    """
    绘制月平均先验通量图

    Parameters
    ----------
    config : dict
        配置字典
    output_path : str, optional
        输出路径 (默认：plots/00_common/flux_maps/prior_flux_monthly.png)
    """
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior_flux = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_flux_monthly_lat_lon.nc'))

    land_mask = get_land_mask(grid)
    data = apply_smoothing(prior_flux['NEE'].data * 1e6, land_mask, sigma=1)

    fig, ax, gl = setup_map_ax(figsize=(10, 8))

    norm = mpl.colors.Normalize(vmin=-2, vmax=2)
    plot = ax.contourf(np.linspace(115, 125, data.shape[1]),
                       np.linspace(-47, -34, data.shape[0]),
                       data, transform=ccrs.PlateCarree(),
                       cmap='PRGn_r', norm=norm, levels=31, extend='both')

    cbar = plt.colorbar(plot, ax=ax, shrink=0.75, extend='both')
    cbar.set_label(label=r'CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', size=6)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title('Prior', fontsize=8)

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/flux_maps/prior_flux_monthly.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    grid.close()
    prior_flux.close()


def plot_post_flux_monthly(config, output_path=None):
    """
    绘制月平均后验通量图
    """
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    post_flux = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_flux_monthly_lat_lon.nc'))

    land_mask = get_land_mask(grid)
    data = apply_smoothing(post_flux['NEE'].data * 1e6, land_mask, sigma=1)

    fig, ax, gl = setup_map_ax(figsize=(10, 8))

    norm = mpl.colors.Normalize(vmin=-2, vmax=2)
    plot = ax.contourf(np.linspace(115, 125, data.shape[1]),
                       np.linspace(-47, -34, data.shape[0]),
                       data, transform=ccrs.PlateCarree(),
                       cmap='PRGn_r', norm=norm, levels=31, extend='both')

    cbar = plt.colorbar(plot, ax=ax, shrink=0.75, extend='both')
    cbar.set_label(label=r'CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', size=6)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title('Posterior', fontsize=8)

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/flux_maps/post_flux_monthly.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    grid.close()
    post_flux.close()


def plot_analysis_increment_monthly(config, output_path=None):
    """
    绘制月平均分析增量图 (后验 - 先验)
    """
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_flux_monthly_lat_lon.nc'))
    post = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_flux_monthly_lat_lon.nc'))

    increment = (post['NEE'] - prior['NEE']).data
    land_mask = get_land_mask(grid)
    data = apply_smoothing(increment * 1e6, land_mask, sigma=1)

    fig, ax, gl = setup_map_ax(figsize=(10, 8))

    norm = mpl.colors.Normalize(vmin=-1, vmax=1)
    plot = ax.contourf(np.linspace(115, 125, data.shape[1]),
                       np.linspace(-47, -34, data.shape[0]),
                       data, transform=ccrs.PlateCarree(),
                       cmap='RdBu_r', norm=norm, levels=31, extend='both')

    cbar = plt.colorbar(plot, ax=ax, shrink=0.75, extend='both')
    cbar.set_label(label=r'CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', size=6)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title('Posterior - Prior', fontsize=8)

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/flux_maps/analysis_increment_monthly.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    grid.close()
    prior.close()
    post.close()


def plot_uncertainty_reduction_monthly(config, output_path=None):
    """
    绘制月平均不确定性减少百分比图
    """
    grid = xr.open_dataset(os.path.join(config['input_dir'], 'grid/grid.nc'))
    prior_sd = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_error_sd_monthly_lat_lon.nc'))
    post_sd = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_error_sd_monthly_lat_lon.nc'))

    reduction = ((prior_sd['NEE_unc'] - post_sd['NEE_unc']) / prior_sd['NEE_unc']).data
    land_mask = get_land_mask(grid)
    data = apply_smoothing(reduction * 100, land_mask, sigma=1)

    fig, ax, gl = setup_map_ax(figsize=(10, 8))

    norm = mpl.colors.Normalize(vmin=0, vmax=25)
    plot = ax.contourf(np.linspace(115, 125, data.shape[1]),
                       np.linspace(-47, -34, data.shape[0]),
                       data, transform=ccrs.PlateCarree(),
                       cmap='Reds', norm=norm, levels=25, extend='max')

    cbar = plt.colorbar(plot, ax=ax, shrink=0.75, extend='max')
    cbar.set_label(label='Percentage [%]', size=6)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title('Uncertainty Reduction', fontsize=8)

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/flux_maps/uncertainty_reduction_monthly.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    grid.close()
    prior_sd.close()
    post_sd.close()


def plot_all_flux_maps(config):
    """
    生成所有空间分布图

    Parameters
    ----------
    config : dict
        配置字典
    """
    print("Generating flux maps...")
    plot_prior_flux_monthly(config)
    plot_post_flux_monthly(config)
    plot_analysis_increment_monthly(config)

    # 不确定性图需要标准差文件
    prior_sd_path = os.path.join(config['output_dir'], config['name'], 'prior_error_sd_monthly_lat_lon.nc')
    if os.path.exists(prior_sd_path):
        plot_uncertainty_reduction_monthly(config)
        print("  Generated uncertainty reduction map")

    print("  Flux maps complete.")
