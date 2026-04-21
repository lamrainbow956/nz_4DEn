"""
Ensemble Kalman Filter (EnKF) package for CarbonWatch-NZ.

Provides ensemble generation, ETKF analysis, localization, and inflation.
"""

from .ensemble import (
    generate_prior_ensemble,
    generate_prior_ensemble_correlated,
    save_ensemble,
    load_ensemble,
)
from .etkf import etkf_analysis, compute_kalman_gain, transform_matrix
from .localization import gaspari_cohn, create_localization_matrix
from .inflation import multiplicative_inflation, additive_inflation
from .diagnostics import ensemble_spread, rmse, rank_histogram
from .cycling_enkf import (
    cycling_ensrf,
    compute_n_cycles,
    compute_cycle_hours,
    get_month_hours,
    build_cycle_prior,
    combine_cycle_products,
)

__all__ = [
    'generate_prior_ensemble',
    'generate_prior_ensemble_correlated',
    'save_ensemble',
    'load_ensemble',
    'etkf_analysis',
    'compute_kalman_gain',
    'gaspari_cohn',
    'create_localization_matrix',
    'multiplicative_inflation',
    'additive_inflation',
    'ensemble_spread',
    'rmse',
    'rank_histogram',
    'cycling_ensrf',
    'compute_n_cycles',
    'compute_cycle_hours',
    'get_month_hours',
    'build_cycle_prior',
    'combine_cycle_products',
]
