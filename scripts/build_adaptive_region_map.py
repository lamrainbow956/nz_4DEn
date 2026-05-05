"""Scoring helpers for adaptive full-coverage region partitioning."""

from __future__ import annotations

import numpy as np


DEFAULT_WEIGHTS = {
    "sensitivity": 0.45,
    "prior_flux": 0.25,
    "prior_variability": 0.15,
    "prior_uncertainty": 0.10,
    "coverage": 0.05,
}


def normalize_metric(values):
    """Min-max normalize finite values and map missing outputs to zero."""
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=float)

    finite_values = array[finite]
    min_value = np.min(finite_values)
    max_value = np.max(finite_values)
    if min_value == max_value:
        return np.zeros(array.shape, dtype=float)

    normalized = (array - min_value) / (max_value - min_value)
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized


def resolve_effective_weights(weights, available_terms):
    """Keep positive available weights and renormalize them to sum to one."""
    available_terms = set(available_terms)
    effective = {}
    for term, weight in weights.items():
        if term not in available_terms:
            continue
        weight = float(weight)
        if not np.isfinite(weight):
            raise ValueError(f"non-finite weight for available term {term}: {weight}")
        if weight > 0.0:
            effective[term] = weight
    total = sum(effective.values())
    if total <= 0.0:
        raise ValueError("no positive weights available for scoring")
    return {term: weight / total for term, weight in effective.items()}


def compute_region_scores(metrics, weights=None):
    """Combine available normalized metrics into adaptive region scores."""
    if weights is None:
        weights = DEFAULT_WEIGHTS

    available_metrics = {
        term: value
        for term, value in metrics.items()
        if value is not None
    }
    effective_weights = resolve_effective_weights(weights, available_metrics.keys())

    normalized_metrics = {}
    expected_shape = None
    for term in effective_weights:
        normalized = normalize_metric(available_metrics[term])
        if expected_shape is None:
            expected_shape = normalized.shape
        elif normalized.shape != expected_shape:
            raise ValueError(f"metric length mismatch for {term}: {normalized.shape} vs {expected_shape}")
        normalized_metrics[term] = normalized

    scores = np.zeros(expected_shape, dtype=float)
    for term, weight in effective_weights.items():
        scores += normalized_metrics[term] * weight
    return scores, effective_weights
