"""
同化器模块 - 基类和数据结构

定义统一的同化方法接口和结果格式
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np
from abc import ABC, abstractmethod


@dataclass
class AssimilationConfig:
    """同化配置数据类

    Attributes:
        window_length: 同化窗口长度（小时）
        cycle_interval: Cycling 间隔（小时）
        n_members: 集合成员数（EnKF）
        obs_error_scale: 观测误差缩放因子
        localization_cutoff: 局地化截断距离（km）
        inflation_factor: 膨胀因子
        extra_config: 额外配置字典
    """
    window_length: int = 24
    cycle_interval: int = 6
    n_members: int = 100
    obs_error_scale: float = 0.1
    localization_cutoff: float = 500.0
    inflation_factor: float = 1.0
    extra_config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'AssimilationConfig':
        """从字典创建配置"""
        known_keys = {
            'window_length', 'cycle_interval', 'n_members',
            'obs_error_scale', 'localization_cutoff', 'inflation_factor'
        }
        known_params = {k: v for k, v in config.items() if k in known_keys}
        extra = {k: v for k, v in config.items() if k not in known_keys}
        return cls(**known_params, extra_config=extra)


@dataclass
class AssimilationResult:
    """同化结果数据类

    Attributes:
        posterior_flux: 后验通量场 (n_time, n_grid)
        posterior_uncertainty: 后验不确定性 (n_time, n_grid)
        prior_flux: 先验通量场（可选）
        diagnostics: 诊断指标字典
        metadata: 元数据字典
    """
    posterior_flux: np.ndarray
    posterior_uncertainty: np.ndarray
    prior_flux: Optional[np.ndarray] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """验证维度一致性"""
        if self.posterior_flux.shape != self.posterior_uncertainty.shape:
            raise ValueError(
                f"通量和不确定性维度不匹配："
                f"{self.posterior_flux.shape} vs {self.posterior_uncertainty.shape}"
            )

    @property
    def n_time(self) -> int:
        """时间步数"""
        return self.posterior_flux.shape[0]

    @property
    def n_grid(self) -> int:
        """网格数"""
        return self.posterior_flux.shape[1]

    @property
    def rmse(self) -> Optional[float]:
        """RMSE（如果有真值）"""
        if 'truth' in self.diagnostics:
            truth = self.diagnostics['truth']
            return float(np.sqrt(np.mean((self.posterior_flux - truth) ** 2)))
        return None


class Assimilator(ABC):
    """同化器抽象基类

    所有同化方法必须继承此类并实现 run() 方法

    Example:
        class MyAssimilator(Assimilator):
            def run(self, year, month, config):
                # 实现同化逻辑
                return AssimilationResult(...)
    """

    def __init__(self, config: Optional[AssimilationConfig] = None):
        """初始化同化器

        Args:
            config: 同化配置，可在 run() 时覆盖
        """
        self._config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        """同化器名称"""
        return self._name

    @property
    def config(self) -> Optional[AssimilationConfig]:
        """当前配置"""
        return self._config

    @abstractmethod
    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        """运行同化

        Args:
            year: 年份
            month: 月份
            config: 同化配置

        Returns:
            result: 同化结果
        """
        pass

    @classmethod
    def required_config_keys(cls) -> list:
        """返回该方法需要的配置键

        Returns:
            配置键列表
        """
        return []

    @classmethod
    def validate_config(cls, config: Dict[str, Any]) -> list:
        """验证配置完整性

        Args:
            config: 配置字典

        Returns:
            错误消息列表（空表示验证通过）
        """
        errors = []
        for key in cls.required_config_keys():
            if key not in config:
                errors.append(f"缺少必需配置键：{key}")
        return errors
