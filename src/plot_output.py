#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Plot inversion output.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
from astropy.convolution import convolve
from astropy.convolution import Gaussian2DKernel
import cartopy.crs as ccrs
from cartopy.io import shapereader
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import os
import pandas as pd
from PIL import Image
import seaborn as sns
import xarray as xr
import yaml
# Suppress specific warnings
import warnings
warnings.filterwarnings(action='ignore', 
                        message='.*Mean of empty slice*')
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def plot_extent_set(ax):
    ax.set_extent([115,125,35,25],crs=ccrs.PlateCarree())

def xylocator(gl):
    gl.xlocator = mticker.FixedLocator([115, 120, 125])
    gl.ylocator = mticker.FixedLocator([25, 30, 35])


def plot_prior_flux_monthly(config):
    """
    Plot monthly mean prior flux map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    prior_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "prior_flux_monthly_lat_lon.nc")
    # Smooth output for plotting
    prior_flux_monthly_lat_lon['NEE'].data = convolve(np.where(grid['land'].data==1,
                                                               prior_flux_monthly_lat_lon['NEE'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    
    xylocator(gl)   
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=-2,vmax=2)
    plot = (prior_flux_monthly_lat_lon['NEE'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='PRGn_r', norm=norm, levels=31,
                                                                   add_colorbar=False, extend='both')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='both')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Prior', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "prior_flux_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_post_flux_monthly(config):
    """
    Plot monthly mean posterior flux map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    post_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "post_flux_monthly_lat_lon.nc")
    # Smooth output for plotting
    post_flux_monthly_lat_lon['NEE'].data = convolve(np.where(grid['land'].data==1,
                                                               post_flux_monthly_lat_lon['NEE'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=-2,vmax=2)
    plot = (post_flux_monthly_lat_lon['NEE'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='PRGn_r', norm=norm, levels=31,
                                                                   add_colorbar=False, extend='both')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='both')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Posterior', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "post_flux_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_true_flux_monthly(config):
    """
    Plot monthly mean true flux map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    true_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "true_flux_monthly_lat_lon.nc")
    # Smooth output for plotting
    true_flux_monthly_lat_lon['NEE'].data = convolve(np.where(grid['land'].data==1,
                                                               true_flux_monthly_lat_lon['NEE'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    xylocator(gl) 
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=-2,vmax=2)
    plot = (true_flux_monthly_lat_lon['NEE'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='PRGn_r', norm=norm, levels=31,
                                                                   add_colorbar=False, extend='both')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='both')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Truth', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "true_flux_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_analysis_increment_monthly(config):
    """
    Plot monthly mean analysis increment flux map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    
    prior_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "prior_flux_monthly_lat_lon.nc")
    post_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "post_flux_monthly_lat_lon.nc")
    analysis_increment_monthly_lat_lon = (post_flux_monthly_lat_lon 
                                          - prior_flux_monthly_lat_lon)
    # Smooth output for plotting
    analysis_increment_monthly_lat_lon['NEE'].data = convolve(np.where(grid['land'].data==1,
                                                               analysis_increment_monthly_lat_lon['NEE'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=-1,vmax=1)
    plot = (analysis_increment_monthly_lat_lon['NEE'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='RdBu_r', norm=norm, levels=31,
                                                                   add_colorbar=False, extend='both')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='both')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Posterior - Prior', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "analysis_increment_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_true_flux_diff_monthly(config):
    """
    Plot monthly mean true - prior flux difference map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    prior_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "prior_flux_monthly_lat_lon.nc")
    true_flux_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "true_flux_monthly_lat_lon.nc")
    true_flux_diff_monthly_lat_lon = (true_flux_monthly_lat_lon 
                                          - prior_flux_monthly_lat_lon)
    # Smooth output for plotting
    true_flux_diff_monthly_lat_lon['NEE'].data = convolve(np.where(grid['land'].data==1,
                                                                   true_flux_diff_monthly_lat_lon['NEE'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    # ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=-1,vmax=1)
    plot = (true_flux_diff_monthly_lat_lon['NEE'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='RdBu_r', norm=norm, levels=31,
                                                                   add_colorbar=False, extend='both')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='both')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Truth - Prior', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "true_flux_diff_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_prior_flux_sd_monthly(config):
    """
    Plot monthly prior flux standard deviation map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    prior_error_sd_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                     f"{config['name']}/" +
                                                     "prior_error_sd_monthly_lat_lon.nc")
    # Smooth output for plotting
    prior_error_sd_monthly_lat_lon['NEE_unc'].data = convolve(np.where(grid['land'].data==1,
                                                                       prior_error_sd_monthly_lat_lon['NEE_unc'].data,np.nan), 
                                                              Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=0,vmax=10)
    plot = (prior_error_sd_monthly_lat_lon['NEE_unc'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                           cmap='Reds', norm=norm, levels=25,
                                                                           add_colorbar=False, extend='max')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='max')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Uncertainty Reduction', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "prior_flux_sd_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_post_flux_sd_monthly(config):
    """
    Plot monthly posterior flux standard deviation map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    post_error_sd_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                                     f"{config['name']}/" +
                                                     "post_error_sd_monthly_lat_lon.nc")
    # Smooth output for plotting
    post_error_sd_monthly_lat_lon['NEE_unc'].data = convolve(np.where(grid['land'].data==1,
                                                                       post_error_sd_monthly_lat_lon['NEE_unc'].data,np.nan), 
                                                              Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    #ishi ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=0,vmax=5)
    plot = (post_error_sd_monthly_lat_lon['NEE_unc'] * 1e6).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                           cmap='Reds', norm=norm, levels=25,
                                                                           add_colorbar=False, extend='max')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='max')
    cbar.set_label(label='CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Uncertainty Reduction', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "post_flux_sd_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_uncertainty_reduction_monthly(config):
    """
    Plot monthly mean true - prior flux difference map
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Load output
    prior_error_sd_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "prior_error_sd_monthly_lat_lon.nc")
    post_error_sd_monthly_lat_lon = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "post_error_sd_monthly_lat_lon.nc")
    uncertainty_reduction_monthly_lat_lon = (prior_error_sd_monthly_lat_lon - post_error_sd_monthly_lat_lon) / prior_error_sd_monthly_lat_lon
    # Smooth output for plotting
    uncertainty_reduction_monthly_lat_lon['NEE_unc'].data = convolve(np.where(grid['land'].data==1,
                                                                   uncertainty_reduction_monthly_lat_lon['NEE_unc'].data,np.nan), 
                                                      Gaussian2DKernel(1), preserve_nan=True)
    # Plot
    plt.style.use('default')
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))
    
    plot_extent_set(ax)
    #ax.set_extent([165, 180, -34, -47.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    xylocator(gl) 
    #gl.xlocator = mticker.FixedLocator([165, 170, 175, 180])
    #gl.ylocator = mticker.FixedLocator([-35, -40, -45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 5, 'color': 'k'}
    gl.ylabel_style = {'size': 5, 'color': 'k'}
    norm = mpl.colors.Normalize(vmin=0,vmax=25)
    plot = (uncertainty_reduction_monthly_lat_lon['NEE_unc'] * 100).plot.contourf(transform=ccrs.PlateCarree(), 
                                                                   cmap='Reds', norm=norm, levels=25,
                                                                   add_colorbar=False, extend='max')
    cbar = plt.colorbar(plot, 
                        ax=ax,
                        shrink=0.75,
                        extend='max')
    cbar.set_label(label='Percentage [%]', 
                    size=6)
    cbar.ax.tick_params(labelsize=6)
    plt.title('Uncertainty Reduction', fontsize=8)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "uncertainty_reduction_monthly.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_flux_summary_monthly(config):
    """
    Plot flux summary
    """
    if config['biosynthType'] != 'None':
        plotnames = ['prior_flux_monthly', 
                     'post_flux_monthly',
                     'true_flux_monthly',
                     'analysis_increment_monthly',
                     'true_flux_diff_monthly',
                     'uncertainty_reduction_monthly']
        images = [Image.open(config['output_dir'] + f"{config['name']}/plots/" +
                             f"{plotname}.png") for plotname in plotnames]
        width, height = images[0].size
        combined_image = Image.new('RGB', (width * 3, height * 2))
        for i in range(2):
            for j in range(3):
                index = i * 3 + j
                if index < len(images):
                    combined_image.paste(images[index], (j * width, i * height))
        combined_image.save(config['output_dir'] + f"{config['name']}/plots/" +
                            'flux_summary_monthly.png')
        plt.close()
    else:
        plotnames = ['prior_flux_monthly', 
                     'post_flux_monthly',
                     'analysis_increment_monthly',
                     'uncertainty_reduction_monthly']
        images = [Image.open(config['output_dir'] + f"{config['name']}/plots/" +
                             f"{plotname}.png") for plotname in plotnames]
        width, height = images[0].size
        combined_image = Image.new('RGB', (width * 2, height * 2))
        for i in range(2):
            for j in range(2):
                index = i * 2 + j
                if index < len(images):
                    combined_image.paste(images[index], (j * width, i * height))
        combined_image.save(config['output_dir'] + f"{config['name']}/plots/" +
                            'flux_summary_monthly.png')
        plt.close()
        
def plot_region_flux_monthly(config):
    """
    Plot monthly mean flux aggregated to regions
    """
    # Read region configs
    config_path = (config['input_dir'] + '/grid/regions/config_regions.yml')
    with open(config_path, 'r') as f:
        region_config = yaml.load(f, Loader=yaml.loader.SafeLoader)
    # Load output data
    prior_flux_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "prior_flux_monthly_reg.nc")
    prior_error_sd_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "prior_error_sd_monthly_reg.nc")
    post_flux_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "post_flux_monthly_reg.nc")
    post_error_sd_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "post_error_sd_monthly_reg.nc")
    if config['biosynthType'] != 'None':
        true_flux_monthly_reg = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "true_flux_monthly_reg.nc")
    # Plot
    sns.set_theme(style="whitegrid")
    if config['biosynthType'] != 'None':
        df = pd.DataFrame({'region':region_config['region_name'][0:15],
                           'prior':prior_flux_monthly_reg['NEE'].data * 1e6,
                           'prior_unc':prior_error_sd_monthly_reg['NEE_unc'].data * 1e6,
                           'posterior':post_flux_monthly_reg['NEE'].data * 1e6,
                           'posterior_unc':post_error_sd_monthly_reg['NEE_unc'].data * 1e6,
                           'true':true_flux_monthly_reg['NEE'].data * 1e6,
                           'true_unc':0}).set_index('region')
        df[['prior','posterior','true']].plot.bar(figsize=(6,4),
                                                  color=['r','b','k'],
                                                  yerr=df[['prior_unc','posterior_unc','true_unc']].to_numpy().T,
                                                  error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5, markeredgewidth=0.5))
    else:
        df = pd.DataFrame({'region':region_config['region_name'][0:15],
                       'prior':prior_flux_monthly_reg['NEE'].data * 1e6,
                       'prior_unc':prior_error_sd_monthly_reg['NEE_unc'].data * 1e6,
                       'posterior':post_flux_monthly_reg['NEE'].data * 1e6,
                       'posterior_unc':post_error_sd_monthly_reg['NEE_unc'].data * 1e6}).set_index('region')
        df = df.astype('float')
        df[['prior','posterior']].plot.bar(figsize=(6,4),
                                            color=['r','b','k'],
                                            yerr=df[['prior_unc','posterior_unc']].to_numpy().T,
                                            error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5, markeredgewidth=0.5))
    plt.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    plt.ylim(-20,20)
    plt.xticks(rotation=60, fontsize=5)
    plt.yticks(np.arange(-20,20,5), fontsize=6)
    plt.xlabel('Region', fontsize=6)
    plt.ylabel('CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
    plt.legend(prop={'size': 6})
    plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.grid(axis='x', linestyle='--', linewidth=0.5)
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                'region_flux_monthly.png', 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_region_timeseries(config):
    """
    Plot flux timeseries aggregated to regions
    """
    # Read region configs
    config_path = (config['input_dir'] + '/grid/regions/config_regions.yml')
    with open(config_path, 'r') as f:
        region_config = yaml.load(f, Loader=yaml.loader.SafeLoader)
    # Load output data
    prior_flux_daily_reg = xr.open_dataset(config['output_dir'] + 
                                           f"{config['name']}/" +
                                           "prior_flux_daily_reg.nc") * 1e6
    prior_error_sd_daily_reg = xr.open_dataset(config['output_dir'] + 
                                               f"{config['name']}/" +
                                               "prior_error_sd_daily_reg.nc") * 1e6
    post_flux_daily_reg = xr.open_dataset(config['output_dir'] + 
                                           f"{config['name']}/" +
                                           "post_flux_daily_reg.nc") * 1e6
    post_error_sd_daily_reg = xr.open_dataset(config['output_dir'] + 
                                               f"{config['name']}/" +
                                               "post_error_sd_daily_reg.nc") * 1e6
    if config['biosynthType'] != 'None':
        true_flux_daily_reg = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/" +
                                              "true_flux_daily_reg.nc") * 1e6
    # Plot
    fig, axs = plt.subplots(nrows=15, ncols=1, figsize=(15, 55))
    plt.subplots_adjust(wspace=0)
    for reg in range(0,15):
        regname = region_config['region_name'][reg]
        ax = plt.subplot(15,1,reg+1)
        plt.axhline(y=0, color='k', linewidth=0.5, linestyle='--', zorder=0)
        ax.plot(prior_flux_daily_reg['t'].data, 
                prior_flux_daily_reg.isel(reg=reg)['NEE'].data, 
                'r')
        ax.fill_between(prior_flux_daily_reg['t'].data, 
                        prior_flux_daily_reg.isel(reg=reg)['NEE'].data
                        - prior_error_sd_daily_reg.isel(reg=reg)['NEE_unc'].data, 
                        prior_flux_daily_reg.isel(reg=reg)['NEE'].data
                        + prior_error_sd_daily_reg.isel(reg=reg)['NEE_unc'].data,
                        color='r',
                        alpha=0.2)
        ax.plot(post_flux_daily_reg['t'].data, 
                post_flux_daily_reg.isel(reg=reg)['NEE'].data, 
                'b')
        ax.fill_between(post_flux_daily_reg['t'].data, 
                        post_flux_daily_reg.isel(reg=reg)['NEE'].data
                        - post_error_sd_daily_reg.isel(reg=reg)['NEE_unc'].data, 
                        post_flux_daily_reg.isel(reg=reg)['NEE'].data
                        + post_error_sd_daily_reg.isel(reg=reg)['NEE_unc'].data,
                        color='b',
                        alpha=0.2)
        if config['biosynthType'] != 'None':
            ax.plot(true_flux_daily_reg['t'].data, 
                    true_flux_daily_reg.isel(reg=reg)['NEE'].data, 
                    'k')
        ax.set_xticks([])
        ax.set_xlabel('Time')
        ax.set_ylabel('CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
        ax.set_ylim(-10,10)
        ax.set_title('{}'.format(regname), fontsize=9)
    # Save plot
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "region_timeseries.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_region_diurnal_cycle(config):
    """
    Plot mean diurnal cycle aggregated to regions
    """
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Read region configs
    config_path = (config['input_dir'] + '/grid/regions/config_regions.yml')
    with open(config_path, 'r') as f:
        region_config = yaml.load(f, Loader=yaml.loader.SafeLoader)
    # Load output
    prior_flux_reg = xr.open_dataset(config['output_dir'] + 
                                     f"{config['name']}/" +
                                     "prior_flux_reg.nc")
    prior_flux_reg = prior_flux_reg.assign_coords(hour=(['time'], (prior_flux_reg['hour'].data+12)%24))
    post_flux_reg = xr.open_dataset(config['output_dir'] + 
                                     f"{config['name']}/" +
                                     "post_flux_reg.nc")
    post_flux_reg = post_flux_reg.assign_coords(hour=(['time'], (post_flux_reg['hour'].data+12)%24))
    if config['biosynthType'] != 'None':
        true_flux_reg = xr.open_dataset(config['output_dir'] + 
                                         f"{config['name']}/" +
                                         "true_flux_reg.nc")
        true_flux_reg = true_flux_reg.assign_coords(hour=(['time'], (true_flux_reg['hour'].data+12)%24))
    # Plot
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(20, 12))
    axes = axes.flatten()
    for reg in grid['reg'].data:
        plt.sca(axes[reg-1])
        
        prior_flux_reg_df = (prior_flux_reg['NEE'] * 1e6).sel(reg=reg).to_dataframe().reset_index()
        post_flux_reg_df = (post_flux_reg['NEE'] * 1e6).sel(reg=reg).to_dataframe().reset_index()
        if config['biosynthType'] != 'None':
            true_flux_reg_df = (true_flux_reg['NEE'] * 1e6).sel(reg=reg).to_dataframe().reset_index()
        plt.axhline(y=0, color='darkgray', linewidth=2)
        sns.lineplot(x='hour', y='NEE', data=prior_flux_reg_df, errorbar='sd', color='r', label='Prior', legend=False)
        sns.lineplot(x='hour', y='NEE', data=post_flux_reg_df, errorbar='sd', color='b', label='Posterior', legend=False)
        if config['biosynthType'] != 'None':
            sns.lineplot(x='hour', y='NEE', data=true_flux_reg_df, errorbar='sd', color='k', label='Truth', legend=False)
        plt.xlabel('Hour of Day (NZST)')
        plt.ylabel('CO$_{2}$ Flux [$\mu$mol CO$_{2}$ m$^{-2}$ s$^{-1}$]')
        plt.xlim(0,21)
        plt.xticks([0,1,2,3,4,5])
        plt.ylim(bottom=-100, top=100)
        plt.title(region_config['region_name'][reg-1])
        handles, labels = plt.gca().get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.07, 1))
    plt.tight_layout()
    plt.savefig(config['output_dir'] + 
                f"{config['name']}/plots/" +
                "region_diurnal_cycle.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_nz_flux_monthly(config):
    """
    Plot monthly mean flux aggregated over New Zealand
    """
    # Load output data
    prior_flux_monthly_nz = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "prior_flux_monthly_nz.nc")
    prior_error_sd_monthly_nz = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "prior_error_sd_monthly_nz.nc")
    post_flux_monthly_nz = xr.open_dataset(config['output_dir'] + 
                                             f"{config['name']}/" +
                                             "post_flux_monthly_nz.nc")
    post_error_sd_monthly_nz = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "post_error_sd_monthly_nz.nc")
    if config['biosynthType'] != 'None':
        true_flux_monthly_nz = xr.open_dataset(config['output_dir'] + 
                                                 f"{config['name']}/" +
                                                 "true_flux_monthly_nz.nc")
    # Plot
    sns.set_theme(style="whitegrid")
    if config['biosynthType'] != 'None':
        df = pd.DataFrame({'prior':prior_flux_monthly_nz['NEE'].data * 1e6,
                           'prior_unc':prior_error_sd_monthly_nz['NEE_unc'].data * 1e6,
                           'posterior':post_flux_monthly_nz['NEE'].data * 1e6,
                           'posterior_unc':post_error_sd_monthly_nz['NEE_unc'].data * 1e6,
                           'true':true_flux_monthly_nz['NEE'].data * 1e6,
                           'true_unc':0})
        df[['prior','posterior','true']].plot.bar(figsize=(6,4),
                                                  color=['r','b','k'],
                                                  yerr=df[['prior_unc','posterior_unc','true_unc']].to_numpy().T,
                                                  error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5, markeredgewidth=0.5))
    else:
        df = pd.DataFrame({'prior':prior_flux_monthly_nz['NEE'].data * 1e6,
                       'prior_unc':prior_error_sd_monthly_nz['NEE_unc'].data * 1e6,
                       'posterior':post_flux_monthly_nz['NEE'].data * 1e6,
                       'posterior_unc':post_error_sd_monthly_nz['NEE_unc'].data * 1e6})
        df = df.astype('float')
        df[['prior','posterior']].plot.bar(figsize=(6,4),
                                            color=['r','b','k'],
                                            yerr=df[['prior_unc','posterior_unc']].to_numpy().T,
                                            error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5, markeredgewidth=0.5))
    plt.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    plt.ylim(-2,2)
    plt.xticks(rotation=60, fontsize=5)
    plt.yticks(np.arange(-2,2,2), fontsize=6)
    plt.ylabel('CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
    plt.legend(prop={'size': 6})
    # Save plot
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                'nz_flux_monthly.png', 
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_nz_timeseries(config):
    """
    Plot flux timeseries aggregated over New Zealand
    """
    # Load output data
    prior_flux_daily_nz = xr.open_dataset(config['output_dir'] + 
                                           f"{config['name']}/" +
                                           "prior_flux_daily_nz.nc") * 1e6
    prior_error_sd_daily_nz = xr.open_dataset(config['output_dir'] + 
                                               f"{config['name']}/" +
                                               "prior_error_sd_daily_nz.nc").isel(nz=0) * 1e6
    post_flux_daily_nz = xr.open_dataset(config['output_dir'] + 
                                           f"{config['name']}/" +
                                           "post_flux_daily_nz.nc") * 1e6
    post_error_sd_daily_nz = xr.open_dataset(config['output_dir'] + 
                                               f"{config['name']}/" +
                                               "post_error_sd_daily_nz.nc").isel(nz=0) * 1e6
    if config['biosynthType'] != 'None':
        true_flux_daily_nz = xr.open_dataset(config['output_dir'] + 
                                              f"{config['name']}/" +
                                              "true_flux_daily_nz.nc") * 1e6
    # Plot
    fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(10, 5))
    plt.subplots_adjust(wspace=0)
    ax = plt.subplot(1,1,1)
    plt.axhline(y=0, color='k', linewidth=0.5, linestyle='--', zorder=0)
    ax.plot(prior_flux_daily_nz['t'].data, 
            prior_flux_daily_nz['NEE'].data, 
            'r')
    ax.fill_between(prior_flux_daily_nz['t'].data, 
                    prior_flux_daily_nz['NEE'].data
                    - prior_error_sd_daily_nz['NEE_unc'].data, 
                    prior_flux_daily_nz['NEE'].data
                    + prior_error_sd_daily_nz['NEE_unc'].data,
                    color='r',
                    alpha=0.2)
    ax.plot(post_flux_daily_nz['t'].data, 
            post_flux_daily_nz['NEE'].data, 
            'b')
    ax.fill_between(post_flux_daily_nz['t'].data, 
                    post_flux_daily_nz['NEE'].data
                    - post_error_sd_daily_nz['NEE_unc'].data, 
                    post_flux_daily_nz['NEE'].data
                    + post_error_sd_daily_nz['NEE_unc'].data,
                    color='b',
                    alpha=0.2)
    if config['biosynthType'] != 'None':
        ax.plot(true_flux_daily_nz['t'].data, 
                true_flux_daily_nz['NEE'].data, 
                'k')
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel('Time')
    ax.set_ylabel('CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
    ax.set_ylim(-5,5)
    ax.set_title('Anji', fontsize=9)
    # Save plot
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "nz_timeseries.png", 
                bbox_inches='tight',
                dpi=600)
    plt.close()

def plot_nz_uncertainty_timeseries(config):
    """
    Plot uncertainty timeseries aggregated over New Zealand
    """
    prior_error_sd_daily_nz = xr.open_dataset(config['output_dir'] +
                                               f"{config['name']}/" +
                                               "prior_error_sd_daily_nz.nc").isel(nz=0) * 1e6
    post_error_sd_daily_nz = xr.open_dataset(config['output_dir'] +
                                              f"{config['name']}/" +
                                              "post_error_sd_daily_nz.nc").isel(nz=0) * 1e6
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(prior_error_sd_daily_nz['time'].data,
            prior_error_sd_daily_nz['NEE_unc'].data,
            color='r',
            label='Prior')
    ax.fill_between(prior_error_sd_daily_nz['time'].data,
                    0,
                    prior_error_sd_daily_nz['NEE_unc'].data,
                    color='r',
                    alpha=0.2)
    ax.plot(post_error_sd_daily_nz['time'].data,
            post_error_sd_daily_nz['NEE_unc'].data,
            color='b',
            label='Posterior')
    ax.fill_between(post_error_sd_daily_nz['time'].data,
                    0,
                    post_error_sd_daily_nz['NEE_unc'].data,
                    color='b',
                    alpha=0.2)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel('Time')
    ax.set_ylabel('CO$_{2}$ Flux Uncertainty [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
    ax.set_title('NZ Uncertainty', fontsize=9)
    ax.legend(prop={'size': 6})
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                "nz_uncertainty_timeseries.png",
                bbox_inches='tight',
                dpi=600)
    plt.close()
    
def plot_observation_timeseries(config):
    """
    Plot observation timeseries
    """
    # Load output data
    observations = xr.open_dataset(config['output_dir'] +  
                                   f"{config['name']}/" +
                                   "observations.nc")
    prior_observations = xr.open_dataset(config['output_dir'] +  
                                         f"{config['name']}/" +
                                         "prior_observations.nc")
    post_observations = xr.open_dataset(config['output_dir'] +  
                                        f"{config['name']}/" +
                                        "post_observations.nc")
    # Plot
    sns.set_theme(style="whitegrid")
    for station in observations['station'].data:
        plt.figure(figsize=(12, 4))
        obs_df = observations['dat_X'].sel(station=station).to_dataframe().reset_index()
        prior_obs_df = prior_observations['dat_X'].sel(station=station).to_dataframe().reset_index()
        post_obs_df = post_observations['dat_X'].sel(station=station).to_dataframe().reset_index()
        plt.axhline(y=0, color='darkgray', linewidth=2)
        sns.lineplot(x='obs_time', y='dat_X', data=prior_obs_df, color='r', linewidth=1, label='Prior')
        sns.lineplot(x='obs_time', y='dat_X', data=post_obs_df, color='b', linewidth=1, label='Posterior')
        sns.lineplot(x='obs_time', y='dat_X', data=obs_df, linestyle='', marker='o', markers=True, color='k', markersize=3, markeredgewidth=0.5, label='Observations')
        plt.xlabel('Time')
        plt.ylabel('CO$_{2}$ (ppm)')
        plt.ylim(bottom=-25, top=25)
        plt.yticks([-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 50])
        plt.legend(loc='upper right')
        plt.title('{}'.format(station))
        plt.tight_layout()
        plt.savefig(config['output_dir'] + f"{config['name']}/plots/" +
                    f"observation_timeseries_{station}.png", 
                    bbox_inches='tight',
                    dpi=600)
        plt.close()
    # Combine into single plot
    plotnames = [config['output_dir'] + f"{config['name']}/plots/" + 
                 f"observation_timeseries_{station}.png" for station in observations['station'].data]
    images = [Image.open(plotname) for plotname in plotnames]
    width, height = images[0].size
    combined_image = Image.new('RGB', (width, height * len(observations['station'].data)))
    for i in range(len(observations['station'].data)):
        index = i
        combined_image.paste(images[index], (0, i * height))
    combined_image.save(config['output_dir'] + f"{config['name']}/plots/" + 
                        'observation_timeseries.png')
    plt.close()
    
def plot_observation_residuals(config):
    """
    Plot observation residuals
    """
    # Load output data
    observations = xr.open_dataset(config['output_dir'] +  
                                   f"{config['name']}/" +
                                   "observations.nc")
    prior_observations = xr.open_dataset(config['output_dir'] +  
                                         f"{config['name']}/" +
                                         "prior_observations.nc")
    post_observations = xr.open_dataset(config['output_dir'] +  
                                        f"{config['name']}/" +
                                        "post_observations.nc")
    width_ratios = [3, 1]
    # Plot
    fig, axs = plt.subplots(
        nrows=len(config['stations']),
        ncols=2,
        figsize=(16, 16),
        gridspec_kw={'width_ratios': width_ratios}  # Set width ratios
    )
    plt.subplots_adjust(wspace=0)
    for i in range(0, len(observations['station'].data)):
        station = observations['station'].data[i]
        observations_s = observations['dat_X'].sel(station=station).data
        prior_observations_s = prior_observations['dat_X'].sel(station=station).data
        post_observations_s = post_observations['dat_X'].sel(station=station).data
        time = observations['obs_time'].data
        residual_1 = prior_observations_s - observations_s
        residual_2 = post_observations_s - observations_s
        axs[i, 0].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
        axs[i, 0].plot(time, residual_1, '.', color='r', label='Prior', markersize=3)
        axs[i, 0].plot(time, residual_2, '.', color='b', label='Posterior', markersize=3)
        axs[i, 0].set_title(station)
        axs[i, 0].set_ylim(-10, 10)
        axs[i, 0].set_xlabel('Time-Step')
        axs[i, 0].set_ylabel('Residual Mole Fraction (ppm) \n (Modelled-Measured)')
        # Plot Histogram
        bins = np.linspace(-10, 10, 40)
        nn = np.histogram(residual_1[~np.isnan(residual_1)], bins)[0]
        nn1 = np.append(nn, 0)
        axs[i, 1].barh(bins, nn1, height=0.5, color='r', edgecolor='k', alpha=0.5)
        nn = np.histogram(residual_2[~np.isnan(residual_2)], bins)[0]
        nn1 = np.append(nn, 0)
        axs[i, 1].barh(bins, nn1, height=0.5, color='b', edgecolor='k', alpha=0.5)
        axs[i, 1].plot(np.arange(1000), np.ones(1000) * np.nanmean(residual_1), '--', color='r',
                       label='Prior, Mean Bias: {:5.2f}'.format(np.nanmean(residual_1)))
        axs[i, 1].plot(np.arange(1000), np.ones(1000) * np.nanmean(residual_2), '--', color='b',
                       label='Posterior, Mean Bias: {:5.2f}'.format(np.nanmean(residual_2)))
        axs[i, 1].set_yticklabels([])
        axs[i, 1].set_xticklabels([])
        axs[i, 1].set_ylim(-10, 10)
        axs[i, 1].set_xlim(0, np.count_nonzero(~np.isnan(observations['dat_X'].data)) / (len(observations['station'].data)))
        axs[i, 1].legend()
    plt.tight_layout()
    plt.savefig(config['output_dir'] + f"{config['name']}/plots/" 
                + 'observation_residuals.png', dpi=800)
    plt.close()

def plot_output(year, month, config):
    """
    Plot inversion output.

    向后兼容包装器 - 调用新的 plotting 模块
    """
    # 使用新绘图模块生成通用图
    from plotting import plot_all_common
    plot_all_common(config, 'variational')
# -----------------------------------------------------------------------------
