"""
测试 Variational Bayesian 适配器
"""

import pytest
import sys
import os

# 添加 src 目录到路径
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from assimilators.variational_adapter import VariationalAssimilator
from assimilators.base import AssimilationConfig


def test_variational_adapter_init():
    """测试初始化"""
    adapter = VariationalAssimilator()
    assert adapter.name == "VariationalAssimilator"
    assert adapter.config is None


def test_variational_adapter_with_config():
    """测试带配置初始化"""
    config = AssimilationConfig(window_length=24, obs_error_scale=0.1)
    adapter = VariationalAssimilator(config)
    assert adapter.config is config
    assert adapter.config.window_length == 24


def test_variational_required_config_keys():
    """测试必需配置键"""
    keys = VariationalAssimilator.required_config_keys()
    assert 'output_dir' in keys
    assert 'name' in keys


def test_variational_validate_config():
    """测试配置验证"""
    # 缺少必需键
    errors = VariationalAssimilator.validate_config({})
    assert len(errors) == 2
    assert 'output_dir' in str(errors[0])
    assert 'name' in str(errors[1])

    # 配置完整
    errors = VariationalAssimilator.validate_config({
        'output_dir': './test',
        'name': 'test_run'
    })
    assert len(errors) == 0


def test_build_legacy_config():
    """测试遗留配置构建"""
    adapter = VariationalAssimilator()
    assim_config = AssimilationConfig(
        window_length=12,
        extra_config={'optchi2': False, 'custom_key': 'value'}
    )
    legacy = adapter._build_legacy_config(assim_config, 2023, 8)

    assert legacy['optchi2'] is False
    assert legacy['sd_scale'] == 'obs'
    assert legacy['use_regional_aggregation'] is False
    assert legacy['custom_key'] == 'value'


@pytest.mark.skip(reason="需要完整的数据文件和输入数据")
def test_variational_run_integration():
    """测试完整运行（集成测试）"""
    adapter = VariationalAssimilator(
        AssimilationConfig(window_length=24, obs_error_scale=0.1)
    )
    config = AssimilationConfig(window_length=24)
    # 需要准备完整的输入数据文件才能运行
    # result = adapter.run(2023, 8, config)
    # assert result.posterior_flux is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
