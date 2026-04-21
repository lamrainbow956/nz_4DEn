"""
测试通用诊断图模块
"""

import matplotlib
matplotlib.use('Agg')

import pytest
import numpy as np
import xarray as xr
import os
import pandas as pd
from plotting.diagnostics_common import (
    plot_observation_residuals,
)


@pytest.fixture
def mock_config(tmp_path):
    """创建模拟配置"""
    output_dir = tmp_path / 'results'
    output_dir.mkdir()
    run_dir = output_dir / 'test_run_2023_08'
    run_dir.mkdir()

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


def test_plot_observation_residuals(mock_config, tmp_path):
    """测试观测残差图生成"""
    output_path = str(tmp_path / 'residuals_test.png')
    plot_observation_residuals(mock_config, output_path=output_path)

    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 0
