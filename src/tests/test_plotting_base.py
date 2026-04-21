"""
测试 plotting 基础工具函数
"""

import os
import pytest
import numpy as np
import xarray as xr
from plotting.base import (
    setup_map_ax,
    apply_smoothing,
    ensure_plot_dir,
    get_land_mask,
)
import matplotlib.pyplot as plt


def test_setup_map_ax():
    """测试地图投影设置"""
    fig, ax, gl = setup_map_ax(figsize=(10, 8))

    # 检查返回类型
    assert fig is not None
    assert ax is not None
    assert gl is not None

    # 检查坐标轴范围 (Mercator 投影返回的是投影坐标)
    # 使用 transform 转换到 PlateCarree 坐标系验证
    from cartopy import crs as ccrs
    extent_pc = ax.get_extent(crs=ccrs.PlateCarree())
    assert abs(extent_pc[0] - 115) < 0.1  # xmin
    assert abs(extent_pc[1] - 125) < 0.1  # xmax
    assert abs(extent_pc[2] - (-47)) < 0.1  # ymin
    assert abs(extent_pc[3] - (-34)) < 0.1  # ymax

    plt.close(fig)


def test_apply_smoothing():
    """测试 Gaussian 平滑"""
    # 创建测试数据
    data = np.random.rand(10, 10)
    land_mask = np.ones((10, 10), dtype=bool)

    smoothed = apply_smoothing(data, land_mask, sigma=1)

    # 检查输出形状
    assert smoothed.shape == data.shape
    # 平滑后不应有 NaN（因为全是陆地）
    assert not np.isnan(smoothed).any()


def test_apply_smoothing_with_ocean():
    """测试带海洋掩码的平滑"""
    data = np.random.rand(10, 10)
    land_mask = np.zeros((10, 10), dtype=bool)
    land_mask[3:7, 3:7] = True  # 中间 4x4 是陆地

    smoothed = apply_smoothing(data, land_mask, sigma=1)

    # 海洋区域应保持 NaN
    assert np.isnan(smoothed[0, 0])  # 海洋
    assert not np.isnan(smoothed[5, 5])  # 陆地


def test_get_land_mask():
    """测试陆地掩码提取"""
    grid = xr.Dataset({
        'land': (['lat', 'lon'], np.array([[1, 0], [1, 1]]))
    })

    land_mask = get_land_mask(grid)

    expected = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(land_mask, expected)


def test_ensure_plot_dir(tmp_path):
    """测试绘图目录创建"""
    config = {
        'output_dir': str(tmp_path),
        'name': 'test_run'
    }

    plot_dir = ensure_plot_dir(config, subdir='test_subdir')

    assert os.path.exists(plot_dir)
    assert 'test_subdir' in plot_dir
