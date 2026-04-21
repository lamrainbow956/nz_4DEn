"""
EnKF diagnostics utilities.

Provides functions for computing ensemble spread, RMSE, and rank histograms.
"""

import numpy as np
from typing import Optional


def ensemble_spread(X: np.ndarray) -> float:
    """
    Compute ensemble spread (mean standard deviation across ensemble members).

    Args:
        X: Ensemble state matrix (n_state, n_members)

    Returns:
        spread: Mean ensemble spread
    """
    return np.mean(np.std(X, axis=1))


def rmse(x_ensemble: np.ndarray, x_true: np.ndarray) -> float:
    """
    Compute RMSE between ensemble mean and truth.

    Args:
        x_ensemble: Ensemble state matrix (n_state, n_members)
        x_true: True state (n_state,)

    Returns:
        rmse: Root mean square error
    """
    x_mean = np.mean(x_ensemble, axis=1)
    return np.sqrt(np.mean((x_mean - x_true) ** 2))


def spread_skill_ratio(X: np.ndarray, x_true: np.ndarray) -> float:
    """
    Compute spread-skill ratio.

    A well-calibrated ensemble should have spread ≈ skill (RMSE).
    Ratio > 1: ensemble is overdispersive
    Ratio < 1: ensemble is underdispersive

    Args:
        X: Ensemble state matrix (n_state, n_members)
        x_true: True state (n_state,)

    Returns:
        ratio: Spread-skill ratio
    """
    spread = ensemble_spread(X)
    skill = rmse(X, x_true)
    return spread / (skill + 1e-10)


def rank_histogram(X: np.ndarray, x_true: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """
    Compute rank histogram for ensemble calibration assessment.

    A well-calibrated ensemble should produce a uniform rank histogram.

    Args:
        X: Ensemble state matrix (n_state, n_members)
        x_true: True state (n_state,)
        n_bins: Number of bins for histogram

    Returns:
        histogram: Rank histogram counts (n_bins,)
    """
    n_state, n_members = X.shape

    # Sort ensemble values at each state
    X_sorted = np.sort(X, axis=1)

    # Find rank of truth at each state
    ranks = np.zeros(n_state, dtype=int)
    for i in range(n_state):
        ranks[i] = np.searchsorted(X_sorted[i, :], x_true[i])

    # Normalize ranks to [0, n_members]
    normalized_ranks = ranks / n_members

    # Compute histogram
    histogram, _ = np.histogram(normalized_ranks, bins=n_bins, range=(0, 1))

    return histogram


def innovation_statistics(y: np.ndarray,
                          H: np.ndarray,
                          X: np.ndarray,
                          R: np.ndarray) -> dict:
    """
    Compute innovation statistics for diagnostics.

    Args:
        y: Innovation vector (obs - H(x_b)) (n_obs,)
        H: Observation operator (n_obs, n_state)
        X: Ensemble (n_state, n_members)
        R: Observation error variance (n_obs,)

    Returns:
        stats: Dictionary with innovation mean, variance, and consistency metrics
    """
    n_members = X.shape[1]

    # Ensemble mean
    x_mean = np.mean(X, axis=1, keepdims=True)

    # Predicted observations
    Hx = H @ x_mean

    # Innovation
    d = y - Hx.flatten()

    # Innovation statistics
    mean_innovation = np.mean(d)
    var_innovation = np.var(d)

    # Expected innovation variance: H @ P @ H.T + R
    X_prime = X - x_mean
    P = X_prime @ X_prime.T / (n_members - 1)
    expected_var = np.diag(H @ P @ H.T) + R
    expected_var_mean = np.mean(expected_var)

    # Consistency ratio (should be ~1 for consistent ensemble)
    consistency_ratio = var_innovation / (expected_var_mean + 1e-10)

    return {
        'mean_innovation': mean_innovation,
        'var_innovation': var_innovation,
        'expected_variance': expected_var_mean,
        'consistency_ratio': consistency_ratio
    }
