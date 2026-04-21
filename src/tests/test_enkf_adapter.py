"""
测试 EnKF 适配器
"""

import pytest
import sys
import os

# 添加 src 目录到路径
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from assimilators.enkf_adapter import EnKFAssimilator
from assimilators.base import AssimilationConfig


def test_enkf_adapter_init():
    """测试初始化"""
    adapter = EnKFAssimilator()
    assert adapter.name == "EnKFAssimilator"
    assert adapter.config is None


def test_enkf_adapter_with_config():
    """测试带配置初始化"""
    config = AssimilationConfig(n_members=50, inflation_factor=1.02)
    adapter = EnKFAssimilator(config)
    assert adapter.config is config
    assert adapter.config.n_members == 50
    assert adapter.config.inflation_factor == 1.02


def test_enkf_required_config_keys():
    """测试必需配置键"""
    keys = EnKFAssimilator.required_config_keys()
    assert 'output_dir' in keys
    assert 'name' in keys
    assert 'n_members' in keys


def test_enkf_validate_config():
    """测试配置验证"""
    # 缺少必需键
    errors = EnKFAssimilator.validate_config({})
    assert len(errors) == 3
    assert 'output_dir' in str(errors[0])
    assert 'name' in str(errors[1])
    assert 'n_members' in str(errors[2])

    # 配置完整
    errors = EnKFAssimilator.validate_config({
        'output_dir': './test',
        'name': 'test_run',
        'n_members': 50
    })
    assert len(errors) == 0


def test_build_legacy_config():
    """测试遗留配置构建"""
    adapter = EnKFAssimilator()
    assim_config = AssimilationConfig(
        n_members=100,
        localization_cutoff=300.0,
        inflation_factor=1.05,
        extra_config={'custom_key': 'value'}
    )
    legacy = adapter._build_legacy_config(assim_config, 2023, 8)

    assert legacy['n_members'] == 100
    assert legacy['enkf'] is True
    assert legacy['use_cycling'] is False
    assert legacy['localization_cutoff'] == 300.0
    assert legacy['inflation_factor'] == 1.05
    assert legacy['custom_key'] == 'value'


@pytest.mark.skip(reason="需要完整的数据文件和输入数据")
def test_enkf_run_integration():
    """测试完整运行（集成测试）"""
    adapter = EnKFAssimilator(
        AssimilationConfig(n_members=50, inflation_factor=1.02)
    )
    config = AssimilationConfig(n_members=50)
    # 需要准备完整的输入数据文件才能运行
    # result = adapter.run(2023, 8, config)
    # assert result.posterior_flux is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
