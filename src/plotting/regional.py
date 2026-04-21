"""
区域分析图模块

生成区域通量柱状图、日变化循环图
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
import xarray as xr
import yaml

from .base import ensure_plot_dir


def plot_region_flux_monthly(config, output_path=None):
    """
    绘制 15 区域月平均通量柱状图
    """
    # 读取区域配置
    config_path = os.path.join(config['input_dir'], 'regions/config_regions.yml')
    if not os.path.exists(config_path):
        print(f"  Skipping regional plot (no config: {config_path})")
        return

    with open(config_path, 'r') as f:
        region_config = yaml.safe_load(f)

    prior = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_flux_monthly_reg.nc'))
    prior_sd = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'prior_error_sd_monthly_reg.nc'))
    post = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_flux_monthly_reg.nc'))
    post_sd = xr.open_dataset(os.path.join(
        config['output_dir'], config['name'], 'post_error_sd_monthly_reg.nc'))

    sns.set_theme(style="whitegrid")
    region_names = region_config.get('region_name', list(range(1, 16)))[0:15]
    df = pd.DataFrame({
        'region': region_names,
        'prior': prior['NEE'].data[0:15] * 1e6,
        'prior_unc': prior_sd['NEE_unc'].data[0:15] * 1e6,
        'posterior': post['NEE'].data[0:15] * 1e6,
        'posterior_unc': post_sd['NEE_unc'].data[0:15] * 1e6
    }).set_index('region')

    fig, ax = plt.subplots(figsize=(6, 4))
    df[['prior', 'posterior']].plot.bar(ax=ax, color=['r', 'b'],
                                         yerr=df[['prior_unc', 'posterior_unc']].to_numpy().T,
                                         error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5))
    ax.axhline(y=0, color='k', linewidth=0.5, linestyle='--')
    ax.set_ylim(-20, 20)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60, fontsize=5)
    ax.set_yticks(np.arange(-20, 20, 5))
    ax.set_xlabel('Region', fontsize=6)
    ax.set_ylabel(r'CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]', fontsize=6)
    ax.legend(prop={'size': 6})

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/regional/region_flux_monthly.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    prior.close()
    prior_sd.close()
    post.close()
    post_sd.close()


def plot_region_diurnal_cycle(config, output_path=None):
    """
    绘制区域日变化循环图 (3x5 面板)
    """
    config_path = os.path.join(config['input_dir'], 'regions/config_regions.yml')
    if not os.path.exists(config_path):
        print(f"  Skipping diurnal cycle plot (no config)")
        return

    with open(config_path, 'r') as f:
        region_config = yaml.safe_load(f)

    prior = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'prior_flux_reg.nc'))
    prior = prior.assign_coords(hour=(['time'], (prior['hour'].data + 12) % 24))
    post = xr.open_dataset(os.path.join(config['output_dir'], config['name'], 'post_flux_reg.nc'))
    post = post.assign_coords(hour=(['time'], (post['hour'].data + 12) % 24))

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(20, 12))
    axes = axes.flatten()

    for i, reg in enumerate(range(15)):  # 只绘制前 15 个区域 (索引 0-14)
        ax = axes[i]
        prior_df = (prior['NEE'] * 1e6).isel(reg=reg).to_dataframe().reset_index()
        post_df = (post['NEE'] * 1e6).isel(reg=reg).to_dataframe().reset_index()

        ax.axhline(y=0, color='darkgray', linewidth=2)
        sns.lineplot(x='hour', y='NEE', data=prior_df, errorbar='sd', color='r', label='Prior', ax=ax)
        sns.lineplot(x='hour', y='NEE', data=post_df, errorbar='sd', color='b', label='Posterior', ax=ax)

        ax.set_xlabel('Hour of Day (NZST)')
        ax.set_ylabel(r'CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]')
        ax.set_xlim(0, 21)
        ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21])
        ax.set_ylim(-100, 100)
        region_name = region_config.get('region_name', list(range(1, 16)))[i]
        ax.set_title(region_name)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.07, 1))

    if output_path is None:
        output_path = ensure_plot_dir(config, '00_common/regional/region_diurnal_cycle.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=600)
    plt.close()

    prior.close()
    post.close()


def plot_all_regional(config):
    """
    生成所有区域分析图
    """
    print("Generating regional plots...")
    plot_region_flux_monthly(config)
    plot_region_diurnal_cycle(config)
    print("  Regional plots complete.")
