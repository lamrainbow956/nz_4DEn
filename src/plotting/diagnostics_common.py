"""
通用诊断图模块

观测残差直方图等所有方法共享的诊断图
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import xarray as xr

from .base import ensure_plot_dir


def plot_observation_residuals(config, output_path=None):
    """
    绘制观测残差图 (Prior vs Posterior)

    每个站点一行，左侧为时间序列残差，右侧为直方图
    """
    observations = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'observations.nc'))
    prior_obs = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_observations.nc'))
    post_obs = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_observations.nc'))

    n_stations = len(observations['station'].data)
    fig, axs = plt.subplots(nrows=n_stations, ncols=2, figsize=(16, 4 * n_stations))

    # 如果只有一个站点，axs 不是二维数组
    if n_stations == 1:
        axs = axs.reshape(1, -1)

    plt.subplots_adjust(wspace=0)

    for i, station in enumerate(observations['station'].data):
        obs = observations['dat_X'].sel(station=station).data
        prior = prior_obs['dat_X'].sel(station=station).data
        post = post_obs['dat_X'].sel(station=station).data
        time = observations['obs_time'].data

        res_prior = prior - obs
        res_post = post - obs

        # 左侧：时间序列残差
        axs[i, 0].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
        axs[i, 0].plot(time, res_prior, '.', color='r', label='Prior', markersize=3)
        axs[i, 0].plot(time, res_post, '.', color='b', label='Posterior', markersize=3)
        axs[i, 0].set_title(f'{station}')
        axs[i, 0].set_ylim(-10, 10)
        axs[i, 0].set_xlabel('Time')
        axs[i, 0].set_ylabel('Residual (ppm)')
        axs[i, 0].legend()

        # 右侧：直方图
        bins = np.linspace(-10, 10, 40)
        axs[i, 1].hist(res_prior[~np.isnan(res_prior)], bins=bins,
                       color='r', alpha=0.5, label='Prior', orientation='horizontal')
        axs[i, 1].hist(res_post[~np.isnan(res_post)], bins=bins,
                       color='b', alpha=0.5, label='Posterior', orientation='horizontal')
        axs[i, 1].axhline(y=np.nanmean(res_prior), color='r', linestyle='--',
                          label=f'Prior bias: {np.nanmean(res_prior):.2f}')
        axs[i, 1].axhline(y=np.nanmean(res_post), color='b', linestyle='--',
                          label=f'Post bias: {np.nanmean(res_post):.2f}')
        axs[i, 1].set_ylim(-10, 10)
        axs[i, 1].legend()

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/diagnostics/observation_residuals.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, dpi=800, bbox_inches='tight')
    plt.close()

    observations.close()
    prior_obs.close()
    post_obs.close()


def plot_all_diagnostics_common(config):
    """
    生成所有通用诊断图
    """
    print("Generating common diagnostics...")
    plot_observation_residuals(config)
    print("  Common diagnostics complete.")
