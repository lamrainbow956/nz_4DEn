"""
测试时间序列图模块
"""

import pytest
import numpy as np
import xarray as xr
import os
from plotting.timeseries import (
    plot_nz_timeseries,
    plot_nz_uncertainty_timeseries,
    plot_observation_timeseries,
)


@pytest.fixture
def mock_config(tmp_path):
    """创建模拟配置"""
    output_dir = tmp_path / 'results'
    output_dir.mkdir()
    run_dir = output_dir / 'test_run_2023_08'
    run_dir.mkdir()
    plots_dir = run_dir / 'plots' / '00_common' / 'observations'
    plots_dir.mkdir(parents=True)

    # 创建模拟 NZ 总量数据
    import pandas as pd
    dates = pd.date_range('2023-08-01', periods=31, freq='D')
    prior_flux = xr.Dataset({
        'NEE': (['t'], np.random.rand(31) * 4 - 2),
        't': (['t'], dates)
    })
    prior_flux.to_netcdf(run_dir / 'prior_flux_daily_nz.nc')

    post_flux = xr.Dataset({
        'NEE': (['t'], np.random.rand(31) * 4 - 2),
        't': (['t'], dates)
    })
    post_flux.to_netcdf(run_dir / 'post_flux_daily_nz.nc')

    prior_sd = xr.Dataset({
        'NEE_unc': (['nz', 't'], np.random.rand(1, 31) * 2),
        't': (['t'], dates)
    })
    prior_sd.to_netcdf(run_dir / 'prior_error_sd_daily_nz.nc')

    post_sd = xr.Dataset({
        'NEE_unc': (['nz', 't'], np.random.rand(1, 31)),
        't': (['t'], dates)
    })
    post_sd.to_netcdf(run_dir / 'post_error_sd_daily_nz.nc')

    # 创建模拟观测数据
    obs_times = pd.date_range('2023-08-01', periods=24, freq='h')
    observations = xr.Dataset({
        'dat_X': (['station', 'obs_time'], np.random.rand(2, 24) * 10),
        'station': (['station'], ['YC', 'HXW']),
        'obs_time': (['obs_time'], obs_times)
    })
    observations.to_netcdf(run_dir / 'observations.nc')

    prior_obs = xr.Dataset({
        'dat_X': (['station', 'obs_time'], np.random.rand(2, 24) * 10),
        'station': (['station'], ['YC', 'HXW']),
        'obs_time': (['obs_time'], obs_times)
    })
    prior_obs.to_netcdf(run_dir / 'prior_observations.nc')

    post_obs = xr.Dataset({
        'dat_X': (['station', 'obs_time'], np.random.rand(2, 24) * 10),
        'station': (['station'], ['YC', 'HXW']),
        'obs_time': (['obs_time'], obs_times)
    })
    post_obs.to_netcdf(run_dir / 'post_observations.nc')

    return {
        'output_dir': str(output_dir),
        'name': 'test_run_2023_08',
    }


def test_plot_nz_timeseries(mock_config, tmp_path):
    """测试 NZ 总量时间序列图生成"""
    output_path = str(tmp_path / 'nz_timeseries_test.png')
    plot_nz_timeseries(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 0


def test_plot_nz_uncertainty_timeseries(mock_config, tmp_path):
    """测试 NZ 不确定性时间序列图生成"""
    output_path = str(tmp_path / 'nz_unc_test.png')
    plot_nz_uncertainty_timeseries(mock_config, output_path=output_path)

    assert os.path.exists(output_path)


def test_plot_observation_timeseries(mock_config, tmp_path):
    """测试观测时间序列图生成"""
    output_path = str(tmp_path / 'obs_timeseries_test.png')
    plot_observation_timeseries(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
