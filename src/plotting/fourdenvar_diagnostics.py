"""
4DEnVar 特有诊断图模块
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import xarray as xr

from .base import ensure_plot_dir


def plot_cost_function_convergence(config, output_path=None):
    """
    绘制代价函数收敛图
    """
    diag_path = os.path.join(config['output_dir'], config['name'], 'fourdenvar_diagnostics.nc')
    if not os.path.exists(diag_path):
        print(f"  Skipping 4DEnVar cost function plot (no diagnostics file)")
        return

    diag = xr.open_dataset(diag_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    if 'J_history' in diag.data_vars:
        ax.semilogy(diag['iteration'].data, diag['J_history'].data, 'o-', color='b')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Cost Function J')
        ax.set_title('4DEnVar Cost Function Convergence')
        ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = ensure_plot_dir(config, '01_diagnostics/fourdenvar/cost_function_convergence.png')

    plt.savefig(output_path if output_path else ensure_plot_dir(config, '01_diagnostics/fourdenvar/cost_function_convergence.png'),
                dpi=600, bbox_inches='tight')
    plt.close()
    diag.close()


def plot_fourdenvar_specific(config):
    """
    生成所有 4DEnVar 特有诊断图
    """
    print("Generating 4DEnVar diagnostics...")
    plot_cost_function_convergence(config)
    print("  4DEnVar diagnostics complete.")
