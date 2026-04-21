"""
Ensemble generation and management for EnKF.

Provides functions to generate prior ensembles with spatial correlation.
"""

import numpy as np
import xarray as xr
import os
from typing import Optional, Dict


def generate_prior_ensemble(prior_flux: xr.Dataset,
                            n_members: int,
                            prior_unc: np.ndarray,
                            seed: int = 42) -> xr.Dataset:
    """
    Generate prior ensemble by perturbing the prior flux.

    Args:
        prior_flux: Prior flux dataset with NEE (time, grid)
        n_members: Number of ensemble members
        prior_unc: Prior uncertainty (time, grid) or scalar
        seed: Random seed for reproducibility

    Returns:
        ensemble: Dataset with NEE_ensemble (time, grid, member)
    """
    np.random.seed(seed)

    n_time = len(prior_flux['time'])
    n_grid = len(prior_flux['grid'])

    # Get prior mean
    prior_mean = prior_flux['NEE'].values

    # Generate perturbations
    if isinstance(prior_unc, np.ndarray):
        if prior_unc.ndim == 2:
            # Uncertainty field (time, grid)
            perturbations = np.random.randn(n_time, n_grid, n_members) * prior_unc[:, :, np.newaxis]
        else:
            # Scalar uncertainty
            perturbations = np.random.randn(n_time, n_grid, n_members) * prior_unc
    else:
        # Scalar uncertainty
        perturbations = np.random.randn(n_time, n_grid, n_members) * prior_unc

    # Create ensemble
    ensemble_data = prior_mean[:, :, np.newaxis] + perturbations

    ds = xr.Dataset(
        data_vars=dict(NEE_ensemble=(['time', 'grid', 'member'], ensemble_data)),
        coords={
            'time': prior_flux['time'],
            'grid': prior_flux['grid'],
            'member': np.arange(1, n_members + 1)
        }
    )

    return ds


def generate_prior_ensemble_correlated(prior_flux: xr.Dataset,
                                        n_members: int,
                                        prior_unc: np.ndarray,
                                        correlation_length: float = 100.0,
                                        grid_coords: Optional[list] = None,
                                        seed: int = 42) -> xr.Dataset:
    """
    Generate prior ensemble with spatial correlation.

    Args:
        prior_flux: Prior flux dataset with NEE (time, grid)
        n_members: Number of ensemble members
        prior_unc: Prior uncertainty field
        correlation_length: Spatial correlation length (km)
        grid_coords: List of (lat, lon) tuples for grid cells
        seed: Random seed

    Returns:
        ensemble: Dataset with correlated NEE_ensemble
    """
    np.random.seed(seed)

    n_time = len(prior_flux['time'])
    n_grid = len(prior_flux['grid'])

    prior_mean = prior_flux['NEE'].values

    # Generate correlated random fields using Gaussian covariance
    if grid_coords is None:
        # Assume uniform grid, use simple exponential correlation
        L = correlation_length
        i = np.arange(n_grid)
        dist = np.abs(i[:, np.newaxis] - i[np.newaxis, :])
        cov = np.exp(-dist / L)
    else:
        # Use haversine distance with exponential correlation
        from sklearn.metrics.pairwise import haversine_distances
        coords_rad = np.radians(np.array(grid_coords))
        dist_km = 6371 * haversine_distances(coords_rad)
        cov = np.exp(-dist_km / correlation_length)

    # Cholesky decomposition for spatial correlation
    try:
        L_chol = np.linalg.cholesky(cov + 1e-6 * np.eye(n_grid))
    except np.linalg.LinAlgError:
        # Add more regularization if needed
        L_chol = np.linalg.cholesky(cov + 0.01 * np.eye(n_grid))

    # Generate uncorrelated random noise
    white_noise = np.random.randn(n_time, n_grid, n_members)

    # Apply spatial correlation
    correlated_noise = np.zeros_like(white_noise)
    for t in range(n_time):
        for m in range(n_members):
            correlated_noise[t, :, m] = L_chol @ white_noise[t, :, m]

    # Scale by uncertainty
    if isinstance(prior_unc, np.ndarray) and prior_unc.ndim == 2:
        perturbations = correlated_noise * prior_unc[:, :, np.newaxis]
    else:
        perturbations = correlated_noise * prior_unc

    ensemble_data = prior_mean[:, :, np.newaxis] + perturbations

    ds = xr.Dataset(
        data_vars=dict(NEE_ensemble=(['time', 'grid', 'member'], ensemble_data)),
        coords={
            'time': prior_flux['time'],
            'grid': prior_flux['grid'],
            'member': np.arange(1, n_members + 1)
        }
    )

    return ds


def save_ensemble(ensemble: xr.Dataset, output_path: str, complevel: int = 4) -> None:
    """
    Save ensemble to NetCDF file.

    Args:
        ensemble: Ensemble dataset
        output_path: Output file path
        complevel: Compression level (1-9)
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ensemble.to_netcdf(output_path, encoding={
        'NEE_ensemble': {'zlib': True, 'complevel': complevel}
    })


def load_ensemble(input_path: str) -> xr.Dataset:
    """
    Load ensemble from NetCDF file.

    Args:
        input_path: Input file path

    Returns:
        ensemble: Ensemble dataset
    """
    return xr.open_dataset(input_path)


def make_positive_definite(cov: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """
    Make a covariance matrix positive definite by adding regularization.

    Args:
        cov: Covariance matrix (n, n)
        epsilon: Regularization parameter

    Returns:
        cov_pd: Positive definite covariance matrix
    """
    n = cov.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Ensure all eigenvalues are positive
    eigenvalues = np.maximum(eigenvalues, epsilon)

    # Reconstruct matrix
    cov_pd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    return cov_pd
