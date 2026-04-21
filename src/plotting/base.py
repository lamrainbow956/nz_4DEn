"""
绘图基础工具函数

提供地图投影、平滑、样式设置等通用功能
"""

from astropy.convolution import convolve, Gaussian2DKernel
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os
import warnings
import xarray as xr

warnings.filterwarnings(action='ignore', message='.*Mean of empty slice*')
warnings.filterwarnings(action='ignore', message='.*divide by zero*')


def setup_map_ax(figsize=(10, 8)):
    """
    创建带有 Cartopy Mercator 投影的新西兰区域地图

    Parameters
    ----------
    figsize : tuple
        图形尺寸 (默认：(10, 8))

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
        带有 NZ 区域设置的 Mercator 投影坐标轴
    gl : cartopy.mpl.gridliner.Gridliner
    """
    plt.style.use('default')
    fig = plt.figure(figsize=figsize)
    ax = plt.subplot(projection=ccrs.Mercator(central_longitude=180))

    # 设置新西兰区域范围
    ax.set_extent([115, 125, -47, -34], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1, edgecolor='black')

    # 添加网格线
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

    return fig, ax, gl


def apply_smoothing(data, land_mask, sigma=1):
    """
    应用 2D Gaussian 平滑，保留海洋区域为 NaN

    Parameters
    ----------
    data : numpy.ndarray
        2D 数据数组
    land_mask : numpy.ndarray
        陆地掩码 (True 表示陆地)
    sigma : float
        Gaussian 核的标准差 (默认：1)

    Returns
    -------
    smoothed : numpy.ndarray
        平滑后的数据，海洋区域保持 NaN
    """
    masked_data = np.where(land_mask, data, np.nan)
    smoothed = convolve(masked_data, Gaussian2DKernel(sigma), preserve_nan=True)
    return smoothed


def ensure_plot_dir(config, subdir=''):
    """
    确保绘图输出目录存在

    Parameters
    ----------
    config : dict
        配置字典，包含 'output_dir' 和 'name'
    subdir : str
        子目录名称 (可选)

    Returns
    -------
    plot_dir : str
        绘图输出目录路径
    """
    base_dir = os.path.join(config['output_dir'], config['name'], 'plots')
    if not subdir:
        os.makedirs(base_dir, exist_ok=True)
        return base_dir

    full_path = os.path.join(base_dir, subdir)
    _, extension = os.path.splitext(full_path)
    if extension:
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        return full_path

    os.makedirs(full_path, exist_ok=True)
    return full_path


def run_output_path(config, filename):
    """
    Return the absolute path to a run-scoped output artifact.
    """
    return os.path.join(config['output_dir'], config['name'], filename)


def have_run_outputs(config, filenames):
    """
    Check whether all run-scoped output artifacts exist.
    """
    return all(os.path.exists(run_output_path(config, filename)) for filename in filenames)


def get_land_mask(grid):
    """
    从网格数据获取陆地掩码

    Parameters
    ----------
    grid : xarray.Dataset
        包含 'land' 变量的网格数据

    Returns
    -------
    land_mask : numpy.ndarray
        布尔数组 (True 表示陆地)
    """
    return grid['land'].data == 1


def load_compatible_grid(config, lat_lon_shape=None):
    """
    Load the grid file that matches a lat/lon output product shape.
    """
    candidate_files = []
    if config.get("use_regional_aggregation", False):
        for key in ("prior_flux_grid_file", "grid_file"):
            value = config.get(key)
            if value:
                candidate_files.append(value)
    candidate_files.append("grid.nc")

    seen = set()
    input_grid_dir = os.path.join(config["input_dir"], "grid")
    for filename in candidate_files:
        if filename in seen:
            continue
        seen.add(filename)
        grid_path = os.path.join(input_grid_dir, filename)
        if not os.path.exists(grid_path):
            continue
        grid = xr.open_dataset(grid_path)
        if lat_lon_shape is None or tuple(grid["land"].shape) == tuple(lat_lon_shape):
            return grid
        grid.close()

    raise FileNotFoundError(
        f"No compatible grid file found for lat/lon shape {lat_lon_shape} in {input_grid_dir}"
    )
