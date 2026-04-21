"""
测试区域分析图模块
"""

import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

import pytest
import numpy as np
import xarray as xr
import os
import yaml
from plotting.regional import (
    plot_region_flux_monthly,
    plot_region_diurnal_cycle,
)


@pytest.fixture
def mock_config(tmp_path):
    """创建模拟配置"""
    output_dir = tmp_path / 'results'
    output_dir.mkdir()
    run_dir = output_dir / 'test_run_2023_08'
    run_dir.mkdir()

    # 创建输入目录和区域配置
    grid_input_dir = tmp_path / 'input' / 'grid'
    regions_dir = grid_input_dir / 'regions'
    regions_dir.mkdir(parents=True)

    region_config = {
        'region_name': [f'Region_{i}' for i in range(1, 16)]
    }
    with open(regions_dir / 'config_regions.yml', 'w') as f:
        yaml.dump(region_config, f)

    # 创建模拟网格
    grid = xr.Dataset({
        'reg': (['grid'], np.arange(1, 16)),  # 1-15
        'land': (['grid'], np.ones(15)),
        'lat': (['grid'], np.linspace(-47, -34, 15)),
        'lon': (['grid'], np.linspace(115, 125, 15))
    })
    grid.to_netcdf(grid_input_dir / 'grid.nc')

    # 创建模拟区域通量数据
    prior_flux = xr.Dataset({
        'NEE': (['reg'], np.random.rand(15) * 4 - 2),
        'reg': (['reg'], np.arange(1, 16))
    })
    prior_flux.to_netcdf(run_dir / 'prior_flux_monthly_reg.nc')

    post_flux = xr.Dataset({
        'NEE': (['reg'], np.random.rand(15) * 4 - 2),
        'reg': (['reg'], np.arange(1, 16))
    })
    post_flux.to_netcdf(run_dir / 'post_flux_monthly_reg.nc')

    prior_sd = xr.Dataset({
        'NEE_unc': (['reg'], np.random.rand(15) * 2),
        'reg': (['reg'], np.arange(1, 16))
    })
    prior_sd.to_netcdf(run_dir / 'prior_error_sd_monthly_reg.nc')

    post_sd = xr.Dataset({
        'NEE_unc': (['reg'], np.random.rand(15)),
        'reg': (['reg'], np.arange(1, 16))
    })
    post_sd.to_netcdf(run_dir / 'post_error_sd_monthly_reg.nc')

    # 创建日变化数据
    prior_daily = xr.Dataset({
        'NEE': (['time', 'reg'], np.random.rand(24, 15) * 4 - 2),
        'hour': (['time'], np.arange(24)),
        'reg': (['reg'], np.arange(1, 16))
    })
    prior_daily.to_netcdf(run_dir / 'prior_flux_reg.nc')

    post_daily = xr.Dataset({
        'NEE': (['time', 'reg'], np.random.rand(24, 15) * 4 - 2),
        'hour': (['time'], np.arange(24)),
        'reg': (['reg'], np.arange(1, 16))
    })
    post_daily.to_netcdf(run_dir / 'post_flux_reg.nc')

    return {
        'output_dir': str(output_dir),
        'name': 'test_run_2023_08',
        'input_dir': str(grid_input_dir)
    }


def test_plot_region_flux_monthly(mock_config, tmp_path):
    """测试区域通量柱状图生成"""
    output_path = str(tmp_path / 'region_flux_test.png')
    plot_region_flux_monthly(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 0


def test_plot_region_diurnal_cycle(mock_config, tmp_path):
    """测试区域日变化循环图生成"""
    output_path = str(tmp_path / 'diurnal_test.png')
    plot_region_diurnal_cycle(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
