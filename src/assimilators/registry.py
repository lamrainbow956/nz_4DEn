"""
同化器注册表和工厂函数

提供同化方法的动态注册、查找和配置验证
"""

from typing import Dict, Type, Optional, List, Any
from .base import Assimilator, AssimilationConfig


class AssimilatorRegistry:
    """同化器注册表（单例模式）

    用法:
        registry = AssimilatorRegistry.get_instance()
        registry.register('enkf', EnKFAssimilator)
        assimilator_class = registry.get('enkf')
    """

    _instance: Optional['AssimilatorRegistry'] = None
    _registry: Dict[str, Type[Assimilator]] = {}

    def __new__(cls) -> 'AssimilatorRegistry':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls) -> 'AssimilatorRegistry':
        """获取注册表单例"""
        return cls()

    def register(self, name: str, assimilator_cls: Type[Assimilator]) -> None:
        """注册同化器

        Args:
            name: 方法名称（用于配置和命令行）
            assimilator_cls: 同化器类
        """
        self._registry[name] = assimilator_cls

    def get(self, name: str) -> Optional[Type[Assimilator]]:
        """获取同化器类

        Args:
            name: 方法名称

        Returns:
            同化器类，未找到返回 None
        """
        return self._registry.get(name)

    def list_methods(self) -> List[str]:
        """列出已注册的方法名称

        Returns:
            方法名称列表
        """
        return list(self._registry.keys())

    def validate_config(
        self,
        method_name: str,
        config: Dict[str, Any]
    ) -> List[str]:
        """验证配置完整性

        Args:
            method_name: 方法名称
            config: 配置字典

        Returns:
            错误消息列表（空表示验证通过）
        """
        assimilator_cls = self.get(method_name)
        if assimilator_cls is None:
            return [f"未知方法：{method_name}"]
        return assimilator_cls.validate_config(config)

    def is_registered(self, name: str) -> bool:
        """检查方法是否已注册"""
        return name in self._registry


def create_assimilator(
    method_name: str,
    config: Optional[AssimilationConfig] = None
) -> Assimilator:
    """创建同化器实例的工厂函数

    Args:
        method_name: 方法名称（如 'variational', 'enkf', 'cycling_enkf'）
        config: 同化配置

    Returns:
        同化器实例

    Raises:
        ValueError: 方法未注册
    """
    registry = AssimilatorRegistry.get_instance()
    assimilator_cls = registry.get(method_name)

    if assimilator_cls is None:
        available = registry.list_methods()
        raise ValueError(
            f"未注册的同化方法：{method_name}。"
            f"可用方法：{', '.join(available) if available else '无'}"
        )

    return assimilator_cls(config=config)


def register_builtin_methods() -> None:
    """注册内置同化方法

    在包导入时调用，注册所有可用的同化方法
    """
    registry = AssimilatorRegistry.get_instance()

    # 延迟导入避免循环依赖
    from .variational_adapter import VariationalAssimilator
    from .enkf_adapter import EnKFAssimilator
    from .cycling_enkf_adapter import CyclingEnKFAssimilator

    registry.register('variational', VariationalAssimilator)
    registry.register('enkf', EnKFAssimilator)
    registry.register('cycling_enkf', CyclingEnKFAssimilator)
