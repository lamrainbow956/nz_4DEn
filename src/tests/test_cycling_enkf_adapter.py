"""
测试 Cycling EnKF 适配器
"""

import pytest
import sys
import os

# 添加 src 目录到路径
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from assimilators.cycling_enkf_adapter import CyclingEnKFAssimilator
from assimilators.base import AssimilationConfig


def test_cycling_adapter_init():
    """测试初始化"""
    adapter = CyclingEnKFAssimilator()
    assert adapter.name == "CyclingEnKFAssimilator"
    assert adapter.config is None


def test_cycling_adapter_with_config():
    """测试带配置初始化"""
    config = AssimilationConfig(
        window_length=8,
        cycle_interval=2,
        n_members=50
    )
    adapter = CyclingEnKFAssimilator(config)
    assert adapter.config is config
    assert adapter.config.window_length == 8
    assert adapter.config.cycle_interval == 2


def test_cycling_required_config_keys():
    """测试必需配置键"""
    keys = CyclingEnKFAssimilator.required_config_keys()
    assert 'output_dir' in keys
    assert 'name' in keys
    assert 'window_length' in keys
    assert 'cycle_interval' in keys


def test_cycling_validate_config():
    """测试配置验证"""
    # 缺少必需键
    errors = CyclingEnKFAssimilator.validate_config({})
    assert len(errors) == 4
    assert 'output_dir' in str(errors[0])
    assert 'name' in str(errors[1])
    assert 'window_length' in str(errors[2])
    assert 'cycle_interval' in str(errors[3])

    # 配置完整
    errors = CyclingEnKFAssimilator.validate_config({
        'output_dir': './test',
        'name': 'test_run',
        'window_length': 8,
        'cycle_interval': 2
    })
    assert len(errors) == 0


def test_build_legacy_config():
    """测试遗留配置构建"""
    adapter = CyclingEnKFAssimilator()
    assim_config = AssimilationConfig(
        window_length=12,
        cycle_interval=3,
        n_members=100,
        localization_cutoff=300.0,
        inflation_factor=1.05,
        extra_config={'overlap_blend_alpha': 0.8, 'custom_key': 'value'}
    )
    legacy = adapter._build_legacy_config(assim_config, 2023, 8)

    assert legacy['enkf'] is True
    assert legacy['use_cycling'] is True
    assert legacy['window_length'] == 12
    assert legacy['cycle_interval'] == 3
    assert legacy['n_members'] == 100
    assert legacy['localization_cutoff'] == 300.0
    assert legacy['inflation_factor'] == 1.05
    assert legacy['overlap_blend_alpha'] == 0.8
    assert legacy['custom_key'] == 'value'


@pytest.mark.skip(reason="需要完整的数据文件和输入数据")
def test_cycling_run_integration():
    """测试完整运行（集成测试）"""
    adapter = CyclingEnKFAssimilator(
        AssimilationConfig(window_length=8, cycle_interval=2, n_members=50)
    )
    config = AssimilationConfig(window_length=8, cycle_interval=2)
    # 需要准备完整的输入数据文件才能运行
    # result = adapter.run(2023, 8, config)
    # assert result.posterior_flux is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
