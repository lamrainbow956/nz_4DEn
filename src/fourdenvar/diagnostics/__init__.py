"""Diagnostics module for 4DEnVar."""

from .chi_squared import calculate_reduced_chi_squared, adjust_obs_error_scale

__all__ = ['calculate_reduced_chi_squared', 'adjust_obs_error_scale']
