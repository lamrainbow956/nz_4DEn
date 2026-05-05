"""Scoring helpers for adaptive full-coverage region partitioning."""

from __future__ import annotations

import csv
from numbers import Integral, Real
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


DEFAULT_WEIGHTS = {
    "sensitivity": 0.45,
    "prior_flux": 0.25,
    "prior_variability": 0.15,
    "prior_uncertainty": 0.10,
    "coverage": 0.05,
}


def validate_mode_inputs(mode, true_flux_path=None):
    """Validate mode-specific inputs for assimilation and OSSE evaluation runs."""
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"assimilation", "osse-eval"}:
        raise ValueError("mode must be 'assimilation' or 'osse-eval'")
    has_true_flux_path = true_flux_path is not None and str(true_flux_path).strip() != ""
    if normalized_mode == "assimilation" and has_true_flux_path:
        raise ValueError("true flux input is only allowed for osse-eval mode")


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


def _validate_integral_id(value, label: str) -> int:
    """Return an integer ID only when conversion would not truncate information."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(label)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and np.isfinite(value) and float(value).is_integer():
        return int(value)
    raise ValueError(label)


def _parse_native_region_id(value, label: str) -> int:
    """Parse CSV native-region IDs without truncating fractional values."""
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError as exc:
            raise ValueError(label) from exc
    return _validate_integral_id(value, label)


def load_metric_table(path):
    """Read native region IDs and metric columns from a CSV file."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "native_region" not in reader.fieldnames:
            raise ValueError("metric table must include a native_region column")

        metric_names = [
            fieldname
            for fieldname in reader.fieldnames
            if fieldname != "native_region"
        ]
        native_regions = []
        metric_values = {metric_name: [] for metric_name in metric_names}

        for row_number, row in enumerate(reader, start=2):
            native_regions.append(
                _parse_native_region_id(
                    row["native_region"],
                    f"native_region must contain integer IDs at CSV row {row_number}",
                )
            )
            for metric_name in metric_names:
                raw_value = row[metric_name]
                try:
                    metric_values[metric_name].append(float(raw_value))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"metric {metric_name} must be numeric at CSV row {row_number}: {raw_value!r}"
                    ) from exc

    if not native_regions:
        raise ValueError("metric table must contain at least one row")

    return native_regions, {
        metric_name: np.asarray(values, dtype=float)
        for metric_name, values in metric_values.items()
    }


def _validate_partition_inputs(
    native_regions: Sequence[int],
    scores: Sequence[float],
) -> Tuple[List[int], np.ndarray]:
    """Normalize partition inputs and reject ambiguous native-region membership."""
    native = [
        _validate_integral_id(region, "native_regions must contain integer IDs")
        for region in native_regions
    ]
    score_array = np.asarray(scores, dtype=float).reshape(-1)
    if len(native) != len(score_array):
        raise ValueError(
            f"native region count {len(native)} does not match score count {len(score_array)}"
        )
    if not np.all(np.isfinite(score_array)):
        raise ValueError("scores must be finite")
    if len(set(native)) != len(native):
        raise ValueError("native_regions contains duplicates")
    return native, score_array


def build_adaptive_groups(
    native_regions: Sequence[int],
    scores: Sequence[float],
    fine_regions: int,
    coarse_regions: int,
) -> Dict[int, List[int]]:
    """Select high-scoring fine regions and group all remaining native regions."""
    native, score_array = _validate_partition_inputs(native_regions, scores)
    fine_regions = int(fine_regions)
    coarse_regions = int(coarse_regions)
    if fine_regions < 0:
        raise ValueError("fine_regions must be >= 0")
    if coarse_regions < 1:
        raise ValueError("coarse_regions must be >= 1")
    if fine_regions >= len(native):
        raise ValueError("fine_regions must be smaller than the number of native regions")

    ordered_indices = sorted(range(len(native)), key=lambda idx: (-score_array[idx], native[idx]))
    fine_indices = set(ordered_indices[:fine_regions])

    groups: Dict[int, List[int]] = {}
    next_group_id = 0
    for idx in ordered_indices[:fine_regions]:
        groups[next_group_id] = [native[idx]]
        next_group_id += 1

    coarse_members = sorted(native[idx] for idx in range(len(native)) if idx not in fine_indices)
    buckets: List[List[int]] = [[] for _ in range(coarse_regions)]
    for offset, region in enumerate(coarse_members):
        buckets[offset % coarse_regions].append(region)

    for bucket in buckets:
        if bucket:
            groups[next_group_id] = bucket
            next_group_id += 1

    return groups


def build_region_map_payload(groups: Mapping[int, Sequence[int]], source_grid_file: str) -> dict:
    """Build the custom native-region-map JSON payload consumed by aggregation code."""
    normalized_groups = {}
    for group_id, members in groups.items():
        normalized_group_id = _validate_integral_id(group_id, "group IDs must be integers")
        if normalized_group_id in normalized_groups:
            raise ValueError("duplicate group IDs after normalization")
        normalized_groups[normalized_group_id] = sorted(
            _validate_integral_id(member, "native region members must be integer IDs")
            for member in members
        )
    all_members = [member for members in normalized_groups.values() for member in members]
    if len(all_members) != len(set(all_members)):
        raise ValueError("region groups contain duplicate native regions")

    return {
        "n_regions": len(normalized_groups),
        "index_space": "native_region",
        "source_grid_file": str(source_grid_file),
        "native_regions": sorted(all_members),
        "region_map": {
            str(group_id): normalized_groups[group_id]
            for group_id in sorted(normalized_groups)
        },
    }
