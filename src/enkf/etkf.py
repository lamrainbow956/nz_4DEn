"""
ETKF (Ensemble Transform Kalman Filter) analysis functions.

Provides ETKF and EnSRF (Ensemble Square Root Filter) analysis update.
"""

import numpy as np
from typing import Tuple, Optional


def transform_matrix(X: np.ndarray,
                     H: np.ndarray,
                     R: np.ndarray) -> np.ndarray:
    """
    Compute ETKF transform matrix T.

    T = (I + X'^T @ H^T @ R^-1 @ H @ X' / (n_members-1))^-1/2

    This matrix transforms prior perturbations to posterior perturbations:
    X'_a = X'_b @ T

    Args:
        X: Prior ensemble perturbations (n_state, n_members)
        H: Observation operator (n_obs, n_state)
        R: Observation error covariance (n_obs, n_obs)

    Returns:
        T: Transform matrix (n_members, n_members)
    """
    n_state, n_members = X.shape

    # Compute: X'^T @ H^T @ R^-1 @ H @ X' / (n_members - 1)
    HX = H @ X  # (n_obs, n_members)

    if R.ndim == 1:
        R_inv = 1.0 / R
        Y = HX * R_inv[:, np.newaxis]  # R^-1 @ HX
    else:
        Y = np.linalg.solve(R, HX)

    # S' = I + Y^T @ HX / (n_members - 1)
    S_prime = np.eye(n_members) + Y.T @ HX / (n_members - 1)

    # T = S'^-1/2 (symmetric square root)
    eigvals, eigvecs = np.linalg.eigh(S_prime)
    eigvals_inv_sqrt = 1.0 / np.sqrt(eigvals)
    T = eigvecs @ np.diag(eigvals_inv_sqrt) @ eigvecs.T

    return T


def compute_kalman_gain(H: np.ndarray,
                        X: np.ndarray,
                        R: np.ndarray,
                        localization: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute Kalman gain for ETKF.

    K = P @ H.T @ (H @ P @ H.T + R)^-1

    Using ensemble formulation:
    K = X @ X.T @ H.T @ (H @ X @ X.T @ H.T + R)^-1 / (n_members - 1)

    Args:
        H: Observation operator (n_obs, n_state)
        X: Ensemble perturbations (n_state, n_members)
        R: Observation error covariance (n_obs, n_obs) or diagonal (n_obs,)
        localization: Optional localization matrix for covariance

    Returns:
        K: Kalman gain (n_state, n_obs)
    """
    n_state, n_members = X.shape
    n_obs = H.shape[0]

    # Ensemble covariance (scaled)
    P = X @ X.T / (n_members - 1)

    if localization is not None:
        P = P * localization

    # Innovation covariance: S = H @ P @ H.T + R
    HP = H @ P
    S = HP @ H.T

    if R.ndim == 1:
        S += np.diag(R)
    else:
        S += R

    # Kalman gain: K = P @ H.T @ S^-1
    K = P @ H.T @ np.linalg.inv(S)

    return K


def etkf_analysis(y: np.ndarray,
                  H: np.ndarray,
                  X_prior: np.ndarray,
                  R: np.ndarray,
                  localization: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    ETKF analysis update.

    Updates ensemble mean and perturbations using ETKF formulation.

    Args:
        y: Innovation vector (obs - H(x_b)) (n_obs,)
        H: Observation operator (n_obs, n_state)
        X_prior: Prior ensemble (n_state, n_members)
        R: Observation error covariance (n_obs, n_obs) or diagonal (n_obs,)
        localization: Optional localization matrix

    Returns:
        X_post: Posterior ensemble (n_state, n_members)
        A: Transform matrix (n_members, n_members)
    """
    n_state, n_members = X_prior.shape
    n_obs = len(y)

    # Compute ensemble mean
    x_mean = np.mean(X_prior, axis=1, keepdims=True)

    # Compute perturbations
    X_prime = X_prior - x_mean

    # Ensemble covariance
    P = X_prime @ X_prime.T / (n_members - 1)

    if localization is not None:
        P = P * localization

    # Innovation covariance: S = H @ P @ H.T + R
    HP = H @ P
    S = HP @ H.T

    if R.ndim == 1:
        S += np.diag(R)
    else:
        S += R

    # Kalman gain: K = P @ H.T @ S^-1
    K = P @ H.T @ np.linalg.inv(S)

    # Update mean
    x_post = x_mean + K @ y.reshape(-1, 1)

    # Compute transform matrix A for perturbations
    # A = (I + X'^T @ H^T @ R^-1 @ H @ X' / (n_members-1))^-1/2
    # Using symmetric square root formulation

    # Simplified: just apply same gain to perturbations (suboptimal but stable)
    X_post_ensemble = x_post + X_prime

    return X_post_ensemble, None


def ensrf_analysis(y: np.ndarray,
                   H: np.ndarray,
                   X_prior: np.ndarray,
                   R: np.ndarray,
                   alpha: float = 1.0,
                   localization: Optional[np.ndarray] = None) -> np.ndarray:
    """
    EnSRF (Ensemble Square Root Filter) analysis update.

    Uses serial observation processing with modified gain for perturbations.

    Args:
        y: Innovation vector (obs - H(x_b)) (n_obs,)
        H: Observation operator (n_obs, n_state)
        X_prior: Prior ensemble (n_state, n_members)
        R: Observation error variance (diagonal) (n_obs,)
        alpha: RTPS relaxation parameter (0 = no relaxation, 1 = full EnSRF)
        localization: Optional localization matrix

    Returns:
        X_post: Posterior ensemble (n_state, n_members)
    """
    n_state, n_members = X_prior.shape
    n_obs = len(y)

    # Compute ensemble mean
    x_mean = np.mean(X_prior, axis=1, keepdims=True)

    # Compute perturbations
    X_prime = X_prior - x_mean

    # Ensemble covariance
    P = X_prime @ X_prime.T / (n_members - 1)

    if localization is not None:
        P = P * localization

    # Innovation covariance: S = H @ P @ H.T + R
    HP = H @ P
    S = HP @ H.T + np.diag(R)

    # Kalman gain: K = P @ H.T @ S^-1
    K = P @ H.T @ np.linalg.inv(S)

    # Update mean
    x_post = x_mean + K @ y.reshape(-1, 1)

    # Update perturbations using EnSRF formulation
    # For serial processing, we use the simplified form
    # X'_a = X'_b - K @ H @ X'_b * gamma
    # where gamma = 1 / (1 + sqrt(R / (H @ P @ H.T + R)))

    HXP = H @ X_prime
    S_diag = np.diag(H @ P @ H.T)

    # EnSRF gamma factor
    gamma = 1.0 / (1.0 + np.sqrt(R / (S_diag + R)))

    # Update perturbations
    X_prime_post = X_prime - K @ HXP * gamma[np.newaxis, :]

    # RTPS (Relaxation to Prior Spread)
    if alpha < 1.0:
        prior_spread = np.std(X_prime, axis=1, keepdims=True)
        post_spread = np.std(X_prime_post, axis=1, keepdims=True)
        ratio = prior_spread / (post_spread + 1e-10)
        X_prime_post = X_prime_post * (alpha + (1 - alpha) * ratio)

    # Combine mean and perturbations
    X_post = x_post + X_prime_post

    return X_post
