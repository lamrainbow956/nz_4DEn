"""
Cycling EnKF 特有诊断图模块
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import xarray as xr

from .base import ensure_plot_dir


def plot_cycle_convergence(config, output_path=None):
    """
    绘制循环收敛图 - 每个 cycle 的 RMSE 变化
    """
    diag_path = os.path.join(config['output_dir'], config['name'], 'cycling_diagnostics.nc')
    if not os.path.exists(diag_path):
        print(f"  Skipping cycle convergence plot (no diagnostics file)")
        return

    diag = xr.open_dataset(diag_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    if 'rmse' in diag.data_vars:
        ax.plot(diag['cycle'].data, diag['rmse'].data, 'o-', color='b')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('RMSE')
        ax.set_title('Cycling EnKF Convergence')
        ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = ensure_plot_dir(config, '01_diagnostics/cycling/cycle_convergence.png')
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    diag.close()


def plot_ensemble_spread_by_cycle(config, output_path=None):
    """
    绘制各 cycle 的集合离散度演化
    """
    diag_path = os.path.join(config['output_dir'], config['name'], 'cycling_diagnostics.nc')
    if not os.path.exists(diag_path):
        return

    diag = xr.open_dataset(diag_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    if 'spread' in diag.data_vars and 'spread_std' in diag.data_vars:
        ax.fill_between(diag['cycle'].data, diag['spread'].data - diag['spread_std'].data,
                        diag['spread'].data + diag['spread_std'].data, alpha=0.3, color='g')
        ax.plot(diag['cycle'].data, diag['spread'].data, 'g-', label='Spread')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('Ensemble Spread')
        ax.set_title('Ensemble Spread Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = ensure_plot_dir(config, '01_diagnostics/cycling/ensemble_spread_by_cycle.png')

    plt.savefig(output_path if output_path else ensure_plot_dir(config, '01_diagnostics/cycling/ensemble_spread_by_cycle.png'),
                dpi=600, bbox_inches='tight')
    plt.close()
    diag.close()


def plot_cycling_specific(config):
    """
    生成所有 Cycling EnKF 特有诊断图
    """
    print("Generating Cycling EnKF diagnostics...")
    plot_cycle_convergence(config)
    plot_ensemble_spread_by_cycle(config)
    print("  Cycling diagnostics complete.")
