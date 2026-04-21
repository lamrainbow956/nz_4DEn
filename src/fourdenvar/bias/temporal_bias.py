"""
时间偏差模型

按小时应用不同的相对偏差参数，缩放为 (1 + beta)
"""

import numpy as np
from .base import BiasModel


class TemporalBiasModel(BiasModel):
    """
    时间偏差模型

    每个小时一个偏差参数，捕捉日变化系统性偏差
    """

    def __init__(self, n_hours: int = 24):
        """
        Args:
            n_hours: 小时数（通常 24）
        """
        super().__init__()
        self.n_hours = n_hours

    def apply(self, flux: np.ndarray) -> np.ndarray:
        """应用时间偏差订正"""
        if not self.is_enabled():
            return flux

        result = flux.copy()

        # Handle both 1D (n_time,) and 2D (n_time, n_grid) flux arrays
        if flux.ndim == 1:
            for t in range(len(flux)):
                hour = t % self.n_hours
                result[t] *= (1.0 + self.beta[hour])
        else:
            n_time = flux.shape[0]
            for t in range(n_time):
                hour = t % self.n_hours
                result[t, :] *= (1.0 + self.beta[hour])

        return result

    def get_beta_size(self) -> int:
        return self.n_hours
