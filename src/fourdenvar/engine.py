"""
4DEnVar 引擎模块

主接口：整合所有组件，提供 run() 方法
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

from .core.state_vector import StateVector
from .core.localization_4d import Localization4DOperator, gaspari_cohn
from .core.hybrid_covariance import HybridCovariance
from .core.optimizer import Optimizer4DEnVar, OptimizeResult
from .core.cost_function import CostFunction4DEnVar
from .bias.base import BiasModel


@dataclass
class FourDEnVarResult:
    """4DEnVar 结果封装"""
    x_initial: StateVector
    x_final: StateVector
    optimize_result: OptimizeResult
    n_iterations: int
    J_history: np.ndarray
    J_prior: float = None  # J value at prior state (for reporting)
    J_posterior: float = None  # J value at posterior state (for reporting)
    # 新增诊断字段
    y_obs: np.ndarray = None      # 观测向量 (n_obs,)
    y_prior: np.ndarray = None    # 先验等效观测 H*x_prior (n_obs,)
    y_posterior: np.ndarray = None  # 后验等效观测 H*x_posterior (n_obs,)

class FourDEnVarEngine:
    """
    4DEnVar 同化引擎
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
                   - localization_cutoff: 空间局地化尺度 (km)
                   - temporal_corr_len: 时间相关尺度 (hours)
                   - hybrid_alpha: 混合协方差权重
                   - max_iterations: 最大迭代次数
        """
        self.config = config

    def _build_bias_prior_vector(self, bias_models: Optional[List[BiasModel]]) -> np.ndarray:
        """Build initial bias parameters from configured prior values."""
        if not bias_models:
            return np.zeros(0)

        bias_prior = []
        for model in bias_models:
            model_name = model.__class__.__name__
            if model_name == 'ScalarBiasModel':
                prior = self.config.get('bias_scalar_prior', 0.0)
            elif model_name == 'TemporalBiasModel':
                prior = self.config.get('bias_temporal_prior', 0.0)
            elif model_name == 'SpatialBiasModel':
                prior = self.config.get('bias_spatial_prior', 0.0)
            else:
                prior = 0.0
            bias_prior.extend([prior] * model.get_beta_size())

        return np.array(bias_prior, dtype=float)

    def run(self,
            x_prior: StateVector,
            H: np.ndarray,
            y: np.ndarray,
            R: np.ndarray,
            B_static: np.ndarray,
            B_flow: np.ndarray,
            bias_models: Optional[List[BiasModel]] = None,
            B_inv_diag: Optional[np.ndarray] = None) -> FourDEnVarResult:
        """
        运行 4DEnVar 同化

        Args:
            x_prior: 先验状态向量
            H: 雅可比矩阵 (n_obs, n_state)
            y: 观测向量 (n_obs,)
            R: 观测误差协方差 (n_obs, n_obs)
            B_static: 静态背景协方差 (n_state, n_state) 或对角线元素 (n_state,)
            B_flow: 流依赖协方差 (n_state, n_state) 或对角线元素 (n_state,)
            bias_models: 偏差模型列表（可选）
            B_inv_diag: B 矩阵逆的对角线元素 (n_state,)，用于大尺度问题

        Returns:
            result: FourDEnVarResult
        """
        H = np.asarray(H, dtype=float)

        # Get state dimension from B matrices
        if B_static.ndim == 1:
            n_state = len(B_static)
        else:
            n_state = B_static.shape[0]

        # Check if using diagonal covariance (1D array)
        is_diagonal = B_static.ndim == 1

        # 1. 构建混合协方差
        alpha = self.config.get('hybrid_alpha', 0.5)
        if is_diagonal:
            # 对角协方差矩阵：直接线性组合
            B_hyb = alpha * B_static + (1 - alpha) * B_flow
            B_hyb_diag = B_hyb  # 保存对角线元素
        else:
            hybrid_cov = HybridCovariance(B_static, B_flow, alpha)
            B_hyb = hybrid_cov.get_hybrid()
            B_hyb_diag = None

        # 2. 构建局地化算子（使用 x_prior 的坐标）
        L_op = Localization4DOperator(
            time_coords=x_prior.time_coords,
            grid_coords=x_prior.grid_coords,
            L_spatial=self.config.get('localization_cutoff', 100.0),
            L_temporal=self.config.get('temporal_corr_len', 6.0)
        )

        # 3. 应用局地化到协方差（确保维度匹配）
        if not is_diagonal:
            B_loc = self._apply_localization(B_hyb, L_op)
        else:
            # 对角矩阵不需要局地化
            B_loc = None  # 标记为 None，稍后处理

        # 4. 构建优化器
        opt = Optimizer4DEnVar(
            max_iter=self.config.get('max_iterations', 100),
            tol=self.config.get('optimization_tol', 1e-6),
            method=self.config.get('optimizer_method', 'L-BFGS-B')
        )

        # 5. 构建代价函数
        x_b = x_prior.to_flat()

        # 使用 B_inv_diag（如果提供）或对角线元素计算 B_inv
        if B_inv_diag is not None:
            # 直接使用提供的 B_inv 对角线
            B_inv_for_cost = B_inv_diag
        elif is_diagonal:
            # 从对角线元素计算 B_inv
            B_inv_for_cost = 1.0 / B_hyb
        else:
            # 完整矩阵，由 cost function 处理
            B_inv_for_cost = None

        # Verify dimensions match
        if not is_diagonal and len(x_b) != B_loc.shape[0]:
            # If dimensions don't match, truncate B_loc to match x_b
            B_loc = B_loc[:len(x_b), :len(x_b)]

        cost_fn = CostFunction4DEnVar(H, y, R, B_loc if not is_diagonal else B_hyb,
                                       x_b, bias_models=bias_models,
                                       B_inv_diag=B_inv_for_cost, is_diagonal=is_diagonal,
                                       config=self.config)

        # 6. 运行优化
        # 如果有偏差模型，需要构建扩展状态向量（通量 + 偏差参数）
        if bias_models:
            n_bias = sum([m.get_beta_size() for m in bias_models])
            bias_prior = self._build_bias_prior_vector(bias_models)
            x0 = np.concatenate([x_b.copy(), bias_prior])
        else:
            x0 = x_b.copy()
            n_bias = 0
            bias_prior = np.zeros(0)

        # Check if two-stage optimization is enabled
        use_two_stage = self.config.get('use_two_stage_optimization', False)

        # Define fun (returns scalar) and grad (returns gradient)
        def fun(x):
            return cost_fn(x)[0]  # Return only J value

        def grad(x):
            return cost_fn(x)[1]  # Return only gradient

        # Compute initial J value at prior state (before optimization)
        J_prior = fun(x0)

        # Track J values during optimization
        J_track = [J_prior]

        def track_fun(x):
            """Wrapper to track J values during optimization"""
            J_val = fun(x)
            J_track.append(J_val)
            return J_val

        if use_two_stage and bias_models:
            # 两阶段优化：
            # 第一阶段：固定 beta=0，只优化通量
            # 第二阶段：固定通量，只优化 beta
            print("  两阶段优化模式:")

            # 第一阶段：固定 beta=0
            print("    阶段 1: 固定 beta=0，优化通量...")
            x0_stage1 = x_b.copy()
            bounds_stage1 = None  # 通量无额外约束

            def fun_stage1(x):
                # 扩展状态向量，beta=0
                x_ext = np.concatenate([x, bias_prior])
                return fun(x_ext)

            def grad_stage1(x):
                x_ext = np.concatenate([x, bias_prior])
                g = grad(x_ext)
                return g[:n_state]

            result_stage1 = opt.minimize(fun_stage1, grad_stage1, x0_stage1, bounds=bounds_stage1)
            x_flux_opt = result_stage1.x

            # 第二阶段：固定通量，只优化 beta
            print("    阶段 2: 固定通量，优化 beta...")
            x0_stage2 = bias_prior.copy()

            def fun_stage2(beta):
                # 扩展状态向量，通量固定
                x_ext = np.concatenate([x_flux_opt, beta])
                return fun(x_ext)

            def grad_stage2(beta):
                x_ext = np.concatenate([x_flux_opt, beta])
                g = grad(x_ext)
                return g[n_state:]

            # Beta 的边界约束
            bounds_stage2 = []
            for m in bias_models:
                unc = m.uncertainty if hasattr(m, 'uncertainty') else 0.5
                bounds_stage2.append((-3 * unc, 3 * unc))

            result_stage2 = opt.minimize(fun_stage2, grad_stage2, x0_stage2, bounds=bounds_stage2)

            # Set optimized beta values to bias models
            idx = 0
            for m in bias_models:
                size = m.get_beta_size()
                m.set_beta(result_stage2.x[idx:idx+size])
                idx += size

            # 组合结果 - 创建 OptimizeResult 对象
            from .core.optimizer import OptimizeResult
            x_final = np.concatenate([x_flux_opt, result_stage2.x])
            opt_result = OptimizeResult(
                x=x_final,
                success=result_stage1.success and result_stage2.success,
                message=f"Stage1: {result_stage1.message}; Stage2: {result_stage2.message}",
                niter=result_stage1.niter + result_stage2.niter,
                nfev=result_stage1.nfev + result_stage2.nfev,
                fun=fun(x_final),
                grad_norm=np.linalg.norm(grad(x_final))
            )
            print(f"    阶段 1: {result_stage1.niter} 迭代，J={result_stage1.fun:.4f}")
            print(f"    阶段 2: {result_stage2.niter} 迭代，J={result_stage2.fun:.4f}, beta={result_stage2.x}")
        else:
            # 标准优化模式
            opt_result = opt.minimize(track_fun, grad, x0)

        # 7. 构建后验状态（只提取通量部分，不包含偏差参数）
        # Note: In cycling mode, bias correction should NOT be applied here because
        # it would compound across cycles. The bias model helps fit observations
        # but the posterior flux is the analysis increment from Stage 1.
        # Bias correction, if needed, should be applied to the final combined product.
        if bias_models:
            x_final_flat = opt_result.x[:n_state]
            x_post = StateVector.from_flat(
                x_final_flat,
                x_prior.time_coords,
                x_prior.grid_coords
            )
            if not self.config.get('use_cycling', False):
                x_post.flux = cost_fn._apply_bias(x_post.flux)
        else:
            x_final_flat = opt_result.x
            x_post = StateVector.from_flat(
                x_final_flat,
                x_prior.time_coords,
                x_prior.grid_coords
            )

        # 8. 记录 J 历史
        # Compute final J value at posterior state
        J_posterior = fun(opt_result.x)
        J_history = np.array([J_prior, J_posterior])

        # 计算诊断变量：y_prior = H*x_prior, y_posterior = H*x_posterior
        # H is available in cost_fn.H or passed as argument
        # For diagonal covariance case, we need to get H from cost_fn
        if hasattr(cost_fn, 'H'):
            H_matrix = cost_fn.H
        else:
            H_matrix = None  # Will be set by caller if needed

        # Compute y_prior and y_posterior if H is available
        if H_matrix is not None:
            x_prior_flat = x_prior.to_flat()
            n_state = len(x_prior_flat)

            # Compute H @ x for prior and posterior
            # Note: x_prior_flat and opt_result.x contain flux values (mol/m2/s)
            # H_matrix units: ppm/(mol/m2/s) (due to 1e6 scaling in stilt2dilution)
            # So flux should be in mol/m2/s (no conversion needed)
            # Also: H_matrix may contain NaN for invalid grid points, replace with 0
            H_safe = np.nan_to_num(H_matrix, nan=0.0)  # Replace NaN with 0

            # Ensure dimension match: H_matrix shape is (n_obs, n_state_H)
            # x_prior_flat shape is (n_state,)
            # opt_result.x may be longer if bias_models are used (includes bias parameters)
            n_state_H = H_matrix.shape[1] if len(H_matrix.shape) > 1 else len(H_matrix)
            n_state_min = min(n_state_H, n_state)

            # No unit conversion needed - H is in ppm/(mol/m2/s) and flux is in mol/m2/s
            y_prior_calc = H_safe[:, :n_state_min] @ x_prior_flat[:n_state_min]

            # For posterior, only use flux part of opt_result.x (exclude bias parameters)
            x_posterior_flat = opt_result.x[:n_state]
            y_posterior_calc = H_safe[:, :n_state_min] @ x_posterior_flat[:n_state_min]
        else:
            y_prior_calc = None
            y_posterior_calc = None

        return FourDEnVarResult(
            x_initial=x_prior,
            x_final=x_post,
            optimize_result=opt_result,
            n_iterations=opt_result.niter,
            J_history=J_history,
            J_prior=J_prior,
            J_posterior=J_posterior,
            y_obs=y,              # 观测向量（从函数参数）
            y_prior=y_prior_calc,   # 先验等效观测
            y_posterior=y_posterior_calc  # 后验等效观测
        )

    def _apply_localization(self, B: np.ndarray, L_op: Localization4DOperator) -> np.ndarray:
        """应用局地化到协方差矩阵"""
        n_state_B = B.shape[0]  # Use B's dimension as reference
        n_state_L = L_op.n_state

        # If dimensions don't match, return B without localization
        # This happens when the state vector size differs from the localization operator
        if n_state_B != n_state_L:
            return B.copy()

        # Fast path: for small matrices, use direct multiplication
        if n_state_B <= 50:
            # Build localization matrix directly
            L_matrix = np.zeros((n_state_B, n_state_B))
            for i in range(n_state_B):
                e_i = np.zeros(n_state_B)
                e_i[i] = 1.0
                L_matrix[:, i] = L_op @ e_i

            # Apply Schur product (element-wise multiplication)
            B_loc = B * L_matrix
        else:
            # For larger matrices, return B without localization
            # (localization would be too expensive)
            B_loc = B.copy()

        return B_loc
