"""
标量偏差模型

单个全局缩放因子：flux_corrected = (1 + beta) * flux
beta=0 时通量不变，beta>0 时通量增加，beta<0 时通量减少
"""

import numpy as np
from .base import BiasModel


class ScalarBiasModel(BiasModel):
    """
    标量偏差模型

    最简单的偏差模型，使用单个全局缩放因子
    flux_corrected = (1 + beta) * flux
    """

    def __init__(self, uncertainty: float = 0.5):
        super().__init__(uncertainty=uncertainty)

    def apply(self, flux: np.ndarray) -> np.ndarray:
        """应用标量偏差订正"""
        if not self.is_enabled():
            return flux
        return flux * (1.0 + self.beta[0])

    def get_beta_size(self) -> int:
        return 1
