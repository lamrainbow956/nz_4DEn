"""
测试空间分布图模块
"""

import pytest
import numpy as np
import xarray as xr
import os
from plotting.flux_maps import (
    plot_prior_flux_monthly,
    plot_post_flux_monthly,
    plot_analysis_increment_monthly,
    plot_uncertainty_reduction_monthly,
)


@pytest.fixture
def mock_config(tmp_path):
    """创建模拟配置"""
    output_dir = tmp_path / 'results'
    output_dir.mkdir()
    run_dir = output_dir / 'test_run_2023_08'
    run_dir.mkdir()
    plots_dir = run_dir / 'plots'
    plots_dir.mkdir(parents=True)

    # 创建模拟输入网格
    input_dir = tmp_path / 'input' / 'grid'
    input_dir.mkdir(parents=True)
    grid = xr.Dataset({
        'land': (['lat', 'lon'], np.ones((10, 10))),
        'lat': (['lat'], np.linspace(-47, -34, 10)),
        'lon': (['lon'], np.linspace(115, 125, 10))
    })
    grid.to_netcdf(input_dir / 'grid.nc')

    # 创建模拟输出数据
    prior_flux = xr.Dataset({
        'NEE': (['lat', 'lon'], np.random.rand(10, 10) * 4 - 2)
    })
    prior_flux.to_netcdf(run_dir / 'prior_flux_monthly_lat_lon.nc')

    post_flux = xr.Dataset({
        'NEE': (['lat', 'lon'], np.random.rand(10, 10) * 4 - 2)
    })
    post_flux.to_netcdf(run_dir / 'post_flux_monthly_lat_lon.nc')

    prior_sd = xr.Dataset({
        'NEE_unc': (['lat', 'lon'], np.random.rand(10, 10) * 10)
    })
    prior_sd.to_netcdf(run_dir / 'prior_error_sd_monthly_lat_lon.nc')

    post_sd = xr.Dataset({
        'NEE_unc': (['lat', 'lon'], np.random.rand(10, 10) * 5)
    })
    post_sd.to_netcdf(run_dir / 'post_error_sd_monthly_lat_lon.nc')

    return {
        'output_dir': str(output_dir),
        'name': 'test_run_2023_08',
        'input_dir': str(tmp_path / 'input')
    }


def test_plot_prior_flux_monthly(mock_config, tmp_path):
    """测试先验通量图生成"""
    output_path = str(tmp_path / 'prior_test.png')
    plot_prior_flux_monthly(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 0


def test_plot_post_flux_monthly(mock_config, tmp_path):
    """测试后验通量图生成"""
    output_path = str(tmp_path / 'post_test.png')
    plot_post_flux_monthly(mock_config, output_path=output_path)

    assert os.path.exists(output_path)


def test_plot_uncertainty_reduction_monthly(mock_config, tmp_path):
    """测试不确定性减少图生成"""
    output_path = str(tmp_path / 'unc_test.png')
    plot_uncertainty_reduction_monthly(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
