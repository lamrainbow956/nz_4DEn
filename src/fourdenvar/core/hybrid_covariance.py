"""
混合协方差模块

B_hyb = alpha * B_static + (1 - alpha) * B_flow
"""

import numpy as np
from scipy.sparse import issparse


class HybridCovariance:
    """
    混合协方差计算器

    组合静态协方差（气候态）和流依赖协方差（集合）
    """

    def __init__(self,
                 B_static: np.ndarray,
                 B_flow: np.ndarray,
                 alpha: float = 0.5):
        """
        Args:
            B_static: 静态协方差矩阵
            B_flow: 流依赖协方差矩阵
            alpha: 混合权重 (0-1), 1=完全静态，0=完全流依赖
        """
        if B_static.shape != B_flow.shape:
            raise ValueError("B_static 和 B_flow 形状必须相同")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha 必须在 [0, 1] 范围内")

        self.B_static = B_static
        self.B_flow = B_flow
        self.alpha = alpha
        self._B_hyb = None

    def get_hybrid(self) -> np.ndarray:
        """计算混合协方差"""
        if self._B_hyb is None:
            self._B_hyb = self.alpha * self.B_static + (1 - self.alpha) * self.B_flow
        return self._B_hyb

    def update_alpha(self, alpha: float):
        """更新混合权重"""
        if not 0 <= alpha <= 1:
            raise ValueError("alpha 必须在 [0, 1] 范围内")
        self.alpha = alpha
        self._B_hyb = None

    def update_flow_covariance(self, B_flow: np.ndarray):
        """更新流依赖协方差"""
        if B_flow.shape != self.B_static.shape:
            raise ValueError("形状不匹配")
        self.B_flow = B_flow
        self._B_hyb = None
