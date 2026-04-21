"""
Ensemble inflation methods for EnKF.

Provides multiplicative and additive inflation to maintain ensemble spread.
"""

import numpy as np


def multiplicative_inflation(X: np.ndarray, inflation_factor: float) -> np.ndarray:
    """
    Apply multiplicative inflation to ensemble perturbations.

    X_inf = mean + sqrt(inflation_factor) * (X - mean)

    Args:
        X: Ensemble state matrix (n_state, n_members)
        inflation_factor: Inflation factor (> 1.0 increases spread)

    Returns:
        X_inf: Inflated ensemble
    """
    n_state, n_members = X.shape

    # Compute ensemble mean
    x_mean = np.mean(X, axis=1, keepdims=True)

    # Compute perturbations
    X_prime = X - x_mean

    # Apply inflation
    X_inf = x_mean + np.sqrt(inflation_factor) * X_prime

    return X_inf


def additive_inflation(X: np.ndarray, noise_cov: np.ndarray) -> np.ndarray:
    """
    Apply additive inflation by adding random noise to ensemble members.

    X_inf = X + epsilon, where epsilon ~ N(0, noise_cov)

    Args:
        X: Ensemble state matrix (n_state, n_members)
        noise_cov: Noise covariance matrix (n_state, n_state) or diagonal (n_state,)

    Returns:
        X_inf: Inflated ensemble
    """
    n_state, n_members = X.shape

    # Generate random noise
    if noise_cov.ndim == 1:
        # Diagonal covariance
        std = np.sqrt(noise_cov)
        noise = np.random.randn(n_state, n_members) * std[:, np.newaxis]
    else:
        # Full covariance (use Cholesky decomposition)
        L = np.linalg.cholesky(noise_cov)
        noise = L @ np.random.randn(n_state, n_members)

    return X + noise
