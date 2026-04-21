"""
测试 AssimilatorRegistry 和工厂函数
"""

import numpy as np
import pytest
import sys
import os

# 添加 src 目录到路径
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from assimilators.registry import AssimilatorRegistry, create_assimilator
from assimilators.base import Assimilator, AssimilationResult, AssimilationConfig


class TestAssimilator(Assimilator):
    """测试用同化器"""

    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        return AssimilationResult(
            posterior_flux=np.ones((24, 10)) * year,
            posterior_uncertainty=np.ones((24, 10)) * 0.1
        )

    @classmethod
    def required_config_keys(cls) -> list:
        return ['window_length']


def test_registry_singleton():
    """测试注册表单例"""
    reg1 = AssimilatorRegistry.get_instance()
    reg2 = AssimilatorRegistry.get_instance()
    assert reg1 is reg2


def test_registry_register_and_get():
    """测试注册和获取"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_method' in registry._registry:
        del registry._registry['test_method']

    registry.register('test_method', TestAssimilator)

    got = registry.get('test_method')
    assert got is TestAssimilator

    got_default = registry.get('nonexistent')
    assert got_default is None


def test_registry_list():
    """测试列出已注册方法"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_method2' in registry._registry:
        del registry._registry['test_method2']

    registry.register('test_method2', TestAssimilator)

    names = registry.list_methods()
    assert 'test_method2' in names


def test_registry_validate_config():
    """测试配置验证"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_validate' in registry._registry:
        del registry._registry['test_validate']

    registry.register('test_validate', TestAssimilator)

    # 缺少必需键
    errors = registry.validate_config('test_validate', {})
    assert len(errors) == 1
    assert 'window_length' in str(errors[0])

    # 配置完整
    errors = registry.validate_config('test_validate', {'window_length': 8})
    assert len(errors) == 0


def test_registry_is_registered():
    """测试 is_registered 方法"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_check' in registry._registry:
        del registry._registry['test_check']

    assert not registry.is_registered('test_check')
    registry.register('test_check', TestAssimilator)
    assert registry.is_registered('test_check')


def test_create_assimilator_factory():
    """测试工厂函数"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_factory' in registry._registry:
        del registry._registry['test_factory']

    registry.register('test_factory', TestAssimilator)

    assimilator = create_assimilator('test_factory')
    assert isinstance(assimilator, TestAssimilator)
    assert assimilator.name == "TestAssimilator"


def test_create_assimilator_not_registered():
    """测试工厂函数处理未注册方法"""
    registry = AssimilatorRegistry.get_instance()

    with pytest.raises(ValueError, match="未注册的同化方法"):
        create_assimilator('nonexistent_method')


def test_create_assimilator_with_config():
    """测试工厂函数带配置创建"""
    registry = AssimilatorRegistry.get_instance()
    # 清理之前的测试残留
    if 'test_with_config' in registry._registry:
        del registry._registry['test_with_config']

    registry.register('test_with_config', TestAssimilator)

    config = AssimilationConfig(window_length=12, n_members=50)
    assimilator = create_assimilator('test_with_config', config)
    assert isinstance(assimilator, TestAssimilator)
    assert assimilator.config is config
    assert assimilator.config.window_length == 12
    assert assimilator.config.n_members == 50


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
