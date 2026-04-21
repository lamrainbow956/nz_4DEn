"""
偏差模型基类

定义偏差模型的抽象接口
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Optional


class BiasModel(ABC):
    """
    偏差模型抽象基类

    所有偏差模型必须实现:
    - apply(): 应用偏差订正
    - get_beta_size(): 返回偏差参数维度
    """

    def __init__(self, uncertainty: float = 0.5):
        self.beta: Optional[np.ndarray] = None
        self._enabled = False
        self.uncertainty = uncertainty  # 偏差参数的先验不确定度

    @abstractmethod
    def apply(self, flux: np.ndarray) -> np.ndarray:
        """
        应用偏差订正到通量场

        Args:
            flux: 原始通量场 (n_time, n_grid)

        Returns:
            flux_corrected: 订正后的通量场
        """
        pass

    @abstractmethod
    def get_beta_size(self) -> int:
        """
        获取偏差参数维度

        Returns:
            n_beta: 偏差参数数量
        """
        pass

    def set_beta(self, beta: np.ndarray):
        """设置偏差参数"""
        if beta.size != self.get_beta_size():
            raise ValueError(
                f"偏差参数维度不匹配：期望 {self.get_beta_size()}, "
                f"得到 {beta.size}"
            )
        self.beta = beta
        self._enabled = True

    def is_enabled(self) -> bool:
        """检查偏差订正是否启用"""
        return self._enabled and self.beta is not None

    def get_beta_vector(self) -> np.ndarray:
        """获取当前偏差参数向量"""
        if self.beta is None:
            return np.zeros(self.get_beta_size())
        return np.asarray(self.beta)
