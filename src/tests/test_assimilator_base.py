"""
测试 Assimilator 抽象基类和结果数据类
"""

import numpy as np
import pytest
import sys
import os

# 添加 src 目录到路径
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from assimilators.base import Assimilator, AssimilationResult, AssimilationConfig


class MockAssimilator(Assimilator):
    """测试用模拟同化器"""

    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        flux = np.ones((24, 10)) * year * month
        unc = np.ones((24, 10)) * 0.1
        return AssimilationResult(
            posterior_flux=flux,
            posterior_uncertainty=unc,
            diagnostics={"test": "passed"}
        )


def test_assimilation_result_creation():
    """测试结果数据类创建"""
    flux = np.ones((24, 10))
    unc = np.ones((24, 10)) * 0.1
    result = AssimilationResult(
        posterior_flux=flux,
        posterior_uncertainty=unc,
        diagnostics={"key": "value"}
    )
    assert result.posterior_flux.shape == (24, 10)
    assert result.posterior_uncertainty.shape == (24, 10)
    assert result.diagnostics["key"] == "value"
    assert result.n_time == 24
    assert result.n_grid == 10


def test_assimilation_result_dimension_mismatch():
    """测试维度不匹配时抛出异常"""
    flux = np.ones((24, 10))
    unc = np.ones((24, 5))  # 维度不匹配
    with pytest.raises(ValueError, match="维度不匹配"):
        AssimilationResult(
            posterior_flux=flux,
            posterior_uncertainty=unc
        )


def test_assimilation_result_rmse():
    """测试 RMSE 计算"""
    flux = np.array([[1.0, 2.0], [3.0, 4.0]])
    unc = np.ones((2, 2)) * 0.1
    truth = np.array([[1.1, 2.1], [3.1, 4.1]])

    result = AssimilationResult(
        posterior_flux=flux,
        posterior_uncertainty=unc,
        diagnostics={"truth": truth}
    )

    rmse = result.rmse
    assert rmse is not None
    assert rmse > 0
    assert np.isclose(rmse, 0.1)


def test_assimilator_abstract_interface():
    """测试抽象基类接口"""
    assimilator = MockAssimilator()
    assert assimilator.name == "MockAssimilator"
    assert assimilator.config is None


def test_assimilator_run():
    """测试 run 方法"""
    assimilator = MockAssimilator()
    config = AssimilationConfig(window_length=8, obs_error_scale=0.1)
    result = assimilator.run(2023, 8, config)
    assert isinstance(result, AssimilationResult)
    assert result.posterior_flux.shape == (24, 10)
    assert result.diagnostics["test"] == "passed"


def test_config_creation():
    """测试配置数据类创建"""
    config = AssimilationConfig()
    assert config.window_length == 24
    assert config.n_members == 100
    assert config.obs_error_scale == 0.1


def test_config_from_dict():
    """测试从字典创建配置"""
    config_dict = {
        'window_length': 12,
        'n_members': 50,
        'extra_key': 'extra_value'
    }
    config = AssimilationConfig.from_dict(config_dict)
    assert config.window_length == 12
    assert config.n_members == 50
    assert config.extra_config.get('extra_key') == 'extra_value'


def test_config_validation():
    """测试配置验证"""
    class StrictAssimilator(Assimilator):
        @classmethod
        def required_config_keys(cls) -> list:
            return ['window_length', 'custom_param']

        def run(self, year, month, config):
            pass

    # 缺少必需键
    errors = StrictAssimilator.validate_config({})
    assert len(errors) == 2
    assert 'window_length' in str(errors[0])
    assert 'custom_param' in str(errors[1])

    # 配置完整
    errors = StrictAssimilator.validate_config({
        'window_length': 8,
        'custom_param': 'value'
    })
    assert len(errors) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
