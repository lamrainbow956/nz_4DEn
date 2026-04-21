"""
同化器模块

提供统一的同化方法接口和注册表机制
"""

from .base import (
    Assimilator,
    AssimilationConfig,
    AssimilationResult,
)
from .registry import (
    AssimilatorRegistry,
    create_assimilator,
    register_builtin_methods,
)

__version__ = '1.0.0'

__all__ = [
    'Assimilator',
    'AssimilationConfig',
    'AssimilationResult',
    'AssimilatorRegistry',
    'create_assimilator',
    'register_builtin_methods',
]

# 注册内置方法
# 注意：这里调用 register_builtin_methods() 会导入所有适配器
# 如果只需要使用部分功能，可以不调用此函数
register_builtin_methods()
