"""
4DEnVar 代价函数模块

J(x) = 0.5 * (x - x_b)^T B^-1 (x - x_b) + 0.5 * (y - Hx)^T R^-1 (y - Hx)
"""

import numpy as np
from typing import Tuple, Optional, List
from fourdenvar.bias.base import BiasModel


class CostFunction4DEnVar:
    """
    4DEnVar 代价函数

    包含背景场项和观测项
    """

    def __init__(self,
                 H: np.ndarray,
                 y: np.ndarray,
                 R: np.ndarray,
                 B: np.ndarray,
                 x_b: np.ndarray,
                 bias_models: List[BiasModel] = None,
                 R_inv: Optional[np.ndarray] = None,
                 B_inv: Optional[np.ndarray] = None,
                 B_inv_diag: Optional[np.ndarray] = None,
                 is_diagonal: bool = False,
                 bias_unc: float = 1.0,
                 config: dict = None):
        """
        Args:
            H: 雅可比矩阵 (n_obs, n_state)
            y: 观测向量 (n_obs,)
            R: 观测误差协方差 (n_obs, n_obs)
            B: 背景场误差协方差 (n_state, n_state) 或对角线元素 (n_state,)
            x_b: 背景场状态 (n_state,)
            bias_models: 偏差模型列表（可选）
            R_inv: R 的逆（可选，如不提供则计算）
            B_inv: B 的逆（可选，如不提供则计算）
            B_inv_diag: B 矩阵逆的对角线元素（可选，用于大尺度问题）
            is_diagonal: B 是否为对角矩阵（一维数组）
            bias_unc: 偏差参数的先验不确定性（默认 1.0）
            config: 配置字典（用于获取 bias_scalar_unc 等参数）
        """
        self.H = H
        self.y = y
        self.R = R
        self.B = B
        self.x_b = x_b
        self.bias_models = bias_models or []
        self.is_diagonal = is_diagonal
        self.config = config or {}

        # Get bias uncertainty from config (overrides default if specified)
        self.bias_unc = self.config.get('bias_scalar_unc', bias_unc)

        self.n_obs = len(y)
        self.n_state = len(x_b)

        # Compute extended state size (flux + all bias parameters)
        self._bias_sizes = [m.get_beta_size() for m in self.bias_models]
        self.n_bias = sum(self._bias_sizes)
        self.n_state_extended = self.n_state + self.n_bias

        if R_inv is None:
            self.R_inv = np.linalg.solve(R, np.eye(len(y)))
        else:
            self.R_inv = R_inv

        # Handle diagonal or full B matrix
        if is_diagonal:
            # B is a 1D array (diagonal elements)
            if B_inv_diag is not None:
                self.B_inv_diag = B_inv_diag
            else:
                self.B_inv_diag = 1.0 / B
        else:
            # Full B matrix
            if B_inv is None:
                self.B_inv_flux = np.linalg.solve(B, np.eye(len(x_b)))
            else:
                self.B_inv_flux = B_inv
            self.B_inv_diag = None  # Not used for full matrix

        # Create extended B_inv matrix for flux + bias parameters
        # Block diagonal: [B_flux, B_bias] where B_bias uses configured uncertainty
        if self.bias_models:
            self.n_bias = sum(self._bias_sizes)
            self.n_state_extended = self.n_state + self.n_bias

            # Use bias_unc from config (already set in __init__)
            bias_prior_inv = np.array([1.0 / (self.bias_unc ** 2)] * self.n_bias)

            if is_diagonal:
                # Extended diagonal B_inv: use 1/unc^2 for bias parameters
                # This sets the strength of the prior constraint on bias
                self.B_inv_extended = np.concatenate([self.B_inv_diag, bias_prior_inv])
            else:
                self.B_inv = np.eye(self.n_state_extended)
                self.B_inv[:self.n_state, :self.n_state] = self.B_inv_flux
                # Set bias prior (diagonal with 1/unc^2)
                for i in range(self.n_bias):
                    self.B_inv[self.n_state + i, self.n_state + i] = bias_prior_inv[i]
        else:
            # No bias models: simple case
            self.n_bias = 0
            self.n_state_extended = self.n_state
            if not is_diagonal:
                self.B_inv = self.B_inv_flux

        # Store flux shape for reshaping
        self._flux_shape = (self.n_state,)
        self.bias_prior = self._build_bias_prior_vector()

        # Set initial beta parameters to zero
        self._init_bias_params()

    def _build_bias_prior_vector(self) -> np.ndarray:
        """Build the prior center for bias parameters from config."""
        if not self.bias_models:
            return np.zeros(0)

        bias_prior = []

        for model in self.bias_models:
            model_name = model.__class__.__name__

            if model_name == 'ScalarBiasModel':
                prior = self.config.get('bias_scalar_prior', 0.0)
                bias_prior.extend([prior] * model.get_beta_size())
            elif model_name == 'TemporalBiasModel':
                prior = self.config.get('bias_temporal_prior', 0.0)
                bias_prior.extend([prior] * model.get_beta_size())
            elif model_name == 'SpatialBiasModel':
                prior = self.config.get('bias_spatial_prior', 0.0)
                bias_prior.extend([prior] * model.get_beta_size())
            else:
                bias_prior.extend([0.0] * model.get_beta_size())

        return np.array(bias_prior, dtype=float)

    def _init_bias_params(self):
        """Initialize bias model parameters to zeros"""
        idx = 0
        for model in self.bias_models:
            size = model.get_beta_size()
            if size > 0:
                model.set_beta(self.bias_prior[idx:idx+size])
            idx += size

    def _apply_bias(self, flux: np.ndarray) -> np.ndarray:
        """Apply all bias models to flux"""
        result = flux.copy()
        for model in self.bias_models:
            if model.is_enabled():
                result = model.apply(result)
        return result

    def _parse_state_vector(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Parse extended state vector into flux and bias parameters

        Args:
            x: Extended state vector [flux, beta_1, beta_2, ...]

        Returns:
            flux: Flux component
            beta_params: Dict of bias parameters
        """
        flux_flat = x[:self.n_state]
        beta_params = {}
        idx = self.n_state

        for i, size in enumerate(self._bias_sizes):
            if size > 0:
                beta_params[i] = x[idx:idx+size]
                idx += size

        return flux_flat, beta_params

    def __call__(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        计算代价函数和梯度

        状态向量布局：
        x = [flux_flat, beta_scalar, beta_spatial, beta_temporal]

        Args:
            x: 扩展状态向量 (n_state_extended,)

        Returns:
            J: 代价值
            grad_J: 梯度 (n_state_extended,)
        """
        # Parse state vector
        flux_flat, beta_params = self._parse_state_vector(x)

        # Set bias model parameters
        for i, model in enumerate(self.bias_models):
            if i in beta_params:
                model.set_beta(beta_params[i])

        # Reconstruct flux field
        flux = flux_flat.reshape(self._flux_shape)

        # Apply bias correction
        flux_corrected = self._apply_bias(flux)

        # Background term
        if self.is_diagonal:
            # For diagonal B: J_b = 0.5 * sum((x_diff^2) * B_inv_diag)
            if self.bias_models:
                x_diff = x - np.concatenate([self.x_b, self.bias_prior])
                if hasattr(self, 'B_inv_extended'):
                    J_b = 0.5 * np.sum(x_diff**2 * self.B_inv_extended)
                else:
                    J_b = 0.5 * np.sum(x_diff**2 * np.concatenate([self.B_inv_diag, np.ones(self.n_bias)]))
            else:
                x_diff = x - self.x_b
                J_b = 0.5 * np.sum(x_diff**2 * self.B_inv_diag)
        else:
            # Full B matrix
            if self.bias_models:
                x_diff = x - np.concatenate([self.x_b, self.bias_prior])
                J_b = 0.5 * x_diff @ self.B_inv @ x_diff
            else:
                x_diff = x - self.x_b
                J_b = 0.5 * x_diff @ self.B_inv @ x_diff

        # Observation term (using corrected flux)
        H_corrected = self._compute_bias_aware_H(flux_corrected)
        y_diff = self.y - H_corrected
        J_o = 0.5 * y_diff @ self.R_inv @ y_diff

        J = J_b + J_o

        # Gradient computation
        grad_J = self._compute_gradient(x, flux_corrected, y_diff, J)

        return J, grad_J

    def _compute_bias_aware_H(self, flux_corrected: np.ndarray) -> np.ndarray:
        """Compute Jacobian作用 with bias-corrected flux"""
        return self.H @ flux_corrected.flatten()

    def _compute_gradient(self, x: np.ndarray, flux_corrected: np.ndarray,
                          y_diff: np.ndarray, J_current: float = None) -> np.ndarray:
        """
        Compute gradient of cost function

        Uses analytical gradient for flux component and
        finite differences for bias parameters

        Args:
            x: State vector
            flux_corrected: Bias-corrected flux
            y_diff: Observation innovation
            J_current: Current cost function value (optional, to avoid recomputation)
        """
        # If no bias models, use simple analytical gradient
        if not self.bias_models:
            # Gradient: B^-1 (x - x_b) - H^T R^-1 (y - Hx)
            if self.is_diagonal:
                # Diagonal B: element-wise multiplication
                grad_b = self.B_inv_diag * (x - self.x_b)
            else:
                grad_b = self.B_inv @ (x - self.x_b)
            grad_o = -self.H.T @ (self.R_inv @ y_diff)
            return grad_b + grad_o

        grad_J = np.zeros(self.n_state_extended)

        # Flux gradient: B^-1 (x - x_b) - H^T R^-1 (y - Hx)
        if self.is_diagonal:
            # Diagonal B: element-wise multiplication
            grad_flux = self.B_inv_diag * (x[:self.n_state] - self.x_b)
        else:
            grad_flux = self.B_inv[:self.n_state, :self.n_state] @ (x[:self.n_state] - self.x_b)
        grad_obs = -self.H.T @ (self.R_inv @ y_diff)
        grad_J[:self.n_state] = grad_flux + grad_obs

        # Compute current J if not provided
        if J_current is None:
            if self.is_diagonal:
                x_diff = x - np.concatenate([self.x_b, self.bias_prior])
                J_current = 0.5 * np.sum(x_diff**2 * self.B_inv_extended) if hasattr(self, 'B_inv_extended') else 0.0
            else:
                x_diff = x - np.concatenate([self.x_b, self.bias_prior])
                J_current = 0.5 * x_diff @ self.B_inv @ x_diff
            J_current += 0.5 * y_diff @ self.R_inv @ y_diff

        # Bias parameter gradients (finite differences)
        eps = 1e-6
        idx = self.n_state
        for i, model in enumerate(self.bias_models):
            size = model.get_beta_size()
            for j in range(size):
                # Perturb beta parameter
                x_pert = x.copy()
                x_pert[idx + j] += eps

                # Set new beta
                beta_params = model.get_beta_vector().copy()
                beta_params[j] += eps
                model.set_beta(beta_params)

                # Compute perturbed flux and cost
                flux_flat = x_pert[:self.n_state]
                flux = flux_flat.reshape(self._flux_shape)
                flux_corrected_pert = self._apply_bias(flux)
                H_pert = self._compute_bias_aware_H(flux_corrected_pert)
                y_diff_pert = self.y - H_pert

                # Compute J_b for perturbed state
                x_diff_pert = x_pert - np.concatenate([self.x_b, self.bias_prior])
                if self.is_diagonal:
                    if hasattr(self, 'B_inv_extended'):
                        J_pert_b = 0.5 * np.sum(x_diff_pert**2 * self.B_inv_extended)
                    else:
                        J_pert_b = 0.5 * np.sum(x_diff_pert**2 * np.concatenate([self.B_inv_diag, np.ones(self.n_bias)]))
                else:
                    J_pert_b = 0.5 * x_diff_pert @ self.B_inv @ x_diff_pert

                J_pert = J_pert_b + 0.5 * y_diff_pert @ self.R_inv @ y_diff_pert

                # Restore original beta
                model.set_beta(x[idx:idx+size] if size > 0 else np.zeros(size))

                # Finite difference gradient
                grad_J[idx + j] = (J_pert - J_current) / eps

            idx += size

        return grad_J
