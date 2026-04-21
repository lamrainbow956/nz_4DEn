"""
绘图模块 - 统一 CarbonWatch-NZ 绘图接口

通用图表所有方法共享，特有诊断图按方法分类
"""

from .base import (
    setup_map_ax,
    apply_smoothing,
    ensure_plot_dir,
    get_land_mask,
)
from .flux_maps import plot_all_flux_maps
from .timeseries import plot_all_timeseries
from .regional import plot_all_regional
from .diagnostics_common import plot_all_diagnostics_common
from .cycling_diagnostics import plot_cycling_specific
from .fourdenvar_diagnostics import plot_fourdenvar_specific
from .enkf_diagnostics import plot_enkf_specific


def plot_all_common(config, method_name):
    """
    生成所有通用图（所有方法共享）

    Parameters
    ----------
    config : dict
        配置字典
    method_name : str
        同化方法名称
    """
    print(f"\nGenerating plots for {method_name}...")
    plot_all_flux_maps(config)
    plot_all_timeseries(config)
    plot_all_regional(config)
    plot_all_diagnostics_common(config)


def plot_method_specific(config, method_name):
    """
    生成方法特有诊断图

    Parameters
    ----------
    config : dict
        配置字典
    method_name : str
        同化方法名称
    """
    if method_name == 'cycling_enkf':
        plot_cycling_specific(config)
    elif method_name == 'fourdenvar':
        plot_fourdenvar_specific(config)
    elif method_name == 'enkf':
        plot_enkf_specific(config)


__version__ = '1.0.0'

__all__ = [
    'setup_map_ax',
    'apply_smoothing',
    'ensure_plot_dir',
    'get_land_mask',
    'plot_all_common',
    'plot_method_specific',
    'plot_all_flux_maps',
    'plot_all_timeseries',
    'plot_all_regional',
    'plot_all_diagnostics_common',
    'plot_cycling_specific',
    'plot_fourdenvar_specific',
    'plot_enkf_specific',
]
