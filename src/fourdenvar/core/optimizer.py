"""
4DEnVar 优化器模块

使用 L-BFGS-B 或 trust-constr 算法最小化代价函数
"""

import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
from dataclasses import dataclass
from typing import Optional, Callable, List, Tuple


@dataclass
class OptimizeResult:
    """优化结果封装"""
    x: np.ndarray
    success: bool
    message: str
    niter: int
    nfev: int
    fun: float
    grad_norm: float


class Optimizer4DEnVar:
    """
    4DEnVar 优化器

    支持 L-BFGS-B 和 trust-constr 算法
    """

    def __init__(self,
                 max_iter: int = 100,
                 tol: float = 1e-6,
                 ftol: float = None,
                 gtol: float = None,
                 method: str = 'L-BFGS-B'):
        """
        Args:
            max_iter: 最大迭代次数
            tol: 收敛容差（如果 ftol/gtol 未提供则使用此值）
            ftol: 函数值变化容差
            gtol: 梯度范数容差
            method: 优化方法 ('L-BFGS-B' 或 'trust-constr')
        """
        self.max_iter = max_iter
        # Use ftol/gtol if provided, otherwise use tol
        self.ftol = ftol if ftol is not None else tol
        self.gtol = gtol if gtol is not None else tol
        self.method = method

    def minimize(self,
                 fun: Callable[[np.ndarray], float],
                 grad: Callable[[np.ndarray], np.ndarray],
                 x0: np.ndarray,
                 bounds: Optional[List[Tuple[float, float]]] = None) -> OptimizeResult:
        """
        最小化目标函数

        Args:
            fun: 目标函数 f(x)
            grad: 梯度函数 grad f(x)
            x0: 初始点
            bounds: 变量边界 (可选)

        Returns:
            result: OptimizeResult
        """
        if self.method == 'trust-constr':
            # trust-constr 需要 Hessian 或近似
            # 注意：由于通量和偏差参数的量级差异很大，需要使用严格的容差
            # 推荐：gtol <= 1e-10, xtol <= 1e-12, barrier_tol <= 1e-12
            result = minimize(
                fun,
                x0,
                method='trust-constr',
                jac=grad,
                bounds=bounds,
                options={
                    'maxiter': self.max_iter,
                    'gtol': self.gtol if self.gtol < 1e-6 else 1e-10,
                    'xtol': self.ftol if self.ftol < 1e-6 else 1e-12,
                    'barrier_tol': self.ftol if self.ftol < 1e-6 else 1e-12,
                }
            )
        else:
            # L-BFGS-B
            # 注意：由于通量和偏差参数的量级差异很大，需要使用严格的容差
            # 对于大规模观测问题（如 496 个观测），需要使用 ftol=1e-15
            # 配置文件中的 optimization_tol 如果大于 1e-10，则自动使用 1e-15
            result = minimize(
                fun,
                x0,
                method='L-BFGS-B',
                jac=grad,
                bounds=bounds,
                options={
                    'maxiter': self.max_iter,
                    'ftol': 1e-15 if self.ftol > 1e-10 else self.ftol,
                    'gtol': self.gtol,
                }
            )

        return OptimizeResult(
            x=result.x,
            success=result.success,
            message=result.message,
            niter=result.nit,
            nfev=result.nfev,
            fun=result.fun,
            grad_norm=np.linalg.norm(grad(result.x))
        )
