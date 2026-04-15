"""
Chi-squared diagnostic for 4DEnVar

Computes reduced chi-squared statistic to assess observation fit quality.
Ideal value is close to 1.0.
"""

import numpy as np


def calculate_reduced_chi_squared(y_obs, y_posterior, R):
    """
    Calculate reduced chi-squared statistic.

    chi2 = (y - Hx)^T * R^-1 * (y - Hx) / n_obs

    Args:
        y_obs: Observation vector (n_obs,)
        y_posterior: Posterior equivalent observations (n_obs,)
        R: Observation error covariance (n_obs, n_obs) or variance scalar

    Returns:
        chi2: Reduced chi-squared statistic
    """
    residual = y_obs - y_posterior

    if np.ndim(R) == 0 or (np.ndim(R) == 1 and len(R) == 1):
        # R is a scalar variance
        chi2 = np.sum(residual**2) / R / len(y_obs)
    elif np.ndim(R) == 1:
        # R is diagonal (variance array)
        chi2 = np.sum(residual**2 / R) / len(y_obs)
    else:
        # R is full covariance matrix
        R_inv = np.linalg.inv(R)
        chi2 = residual.T @ R_inv @ residual / len(y_obs)

    return chi2


def adjust_obs_error_scale(chi2, current_scale, target=1.0):
    """
    Adjust observation error scale based on chi-squared.

    If chi2 > target: residuals too large, increase observation error
    If chi2 < target: residuals too small, decrease observation error

    Args:
        chi2: Current chi-squared value
        current_scale: Current observation error scale
        target: Target chi-squared value (default 1.0)

    Returns:
        new_scale: Adjusted observation error scale
    """
    # Scale factor: sqrt(chi2/target)
    # If chi2 > target: factor > 1, increase error
    # If chi2 < target: factor < 1, decrease error
    new_scale = current_scale * np.sqrt(chi2 / target)

    # Limit change magnitude to avoid instability
    new_scale = np.clip(new_scale, current_scale * 0.5, current_scale * 2.0)

    return new_scale
