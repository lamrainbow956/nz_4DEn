"""
Gaspari-Cohn localization functions for EnKF.

Provides correlation functions and localization matrix construction.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.metrics.pairwise import haversine_distances
from typing import List, Tuple


def _create_gc_interpolator():
    """Create PCHIP interpolator for Gaspari-Cohn function."""
    r_points = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    gc_values = np.array([1.0, 0.6067708, 0.4, 0.15, 0.0])
    return PchipInterpolator(r_points, gc_values)


_gc_interp = _create_gc_interpolator()


def gaspari_cohn(r: np.ndarray) -> np.ndarray:
    """
    Gaspari-Cohn localization function.

    GC(r) is a positive definite function used for covariance localization.
    It approximates a Gaussian correlation function and has compact support at r=2.

    Args:
        r: Normalized distance (distance / localization_radius)

    Returns:
        correlation values
    """
    r = np.abs(r)
    result = np.zeros_like(r, dtype=float)
    mask = r < 2
    result[mask] = _gc_interp(r[mask])
    return result


def create_localization_matrix(grid_coords: List[Tuple[float, float]],
                                localization_radius: float = 100.0) -> np.ndarray:
    """
    Create spatial localization matrix using Gaspari-Cohn function.

    Args:
        grid_coords: List of (lat, lon) tuples for each grid cell
        localization_radius: Localization radius in km

    Returns:
        L: Localization matrix (n_grid, n_grid)
    """
    n_grid = len(grid_coords)
    L = np.zeros((n_grid, n_grid))

    # Convert coords to radians for haversine distance
    coords_rad = np.radians(np.array(grid_coords))

    # Compute pairwise distances (km)
    dist_matrix = 6371 * haversine_distances(coords_rad)

    # Apply Gaspari-Cohn function
    r_normalized = dist_matrix / localization_radius
    L = gaspari_cohn(r_normalized)

    return L


def apply_localization(covariance: np.ndarray,
                       localization_matrix: np.ndarray,
                       state_dim: int = None) -> np.ndarray:
    """
    Apply localization to covariance matrix via Schur (element-wise) product.

    Args:
        covariance: Covariance matrix to localize
        localization_matrix: Pre-computed localization matrix
        state_dim: State dimension (for time-dependent localization)

    Returns:
        localized_covariance: Covariance after applying localization
    """
    return covariance * localization_matrix


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute haversine distance between two points on Earth.

    Args:
        lat1, lon1: First point coordinates (degrees)
        lat2, lon2: Second point coordinates (degrees)

    Returns:
        distance: Distance in km
    """
    from sklearn.metrics.pairwise import haversine_distances
    import numpy as np

    coords1 = np.radians([[lat1, lon1]])
    coords2 = np.radians([[lat2, lon2]])

    return 6371 * haversine_distances(coords1, coords2)[0, 0]
