"""Scoring helpers for adaptive full-coverage region partitioning."""

from __future__ import annotations

import argparse
import csv
import json
import re
from numbers import Integral, Real
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_WEIGHTS = {
    "sensitivity": 0.45,
    "prior_flux": 0.25,
    "prior_variability": 0.15,
    "prior_uncertainty": 0.10,
    "coverage": 0.05,
}
TAG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def validate_mode_inputs(mode, true_flux_path=None):
    """Validate mode-specific inputs for assimilation and OSSE evaluation runs."""
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"assimilation", "osse-eval"}:
        raise ValueError("mode must be 'assimilation' or 'osse-eval'")
    has_true_flux_path = true_flux_path is not None and str(true_flux_path).strip() != ""
    if normalized_mode == "assimilation" and has_true_flux_path:
        raise ValueError("true flux input is only allowed for osse-eval mode")


def validate_output_tag(tag):
    """Validate output tags before using them in paths or filenames."""
    normalized = str(tag).strip()
    if not normalized:
        raise ValueError("tag must not be empty")
    if normalized in {".", ".."}:
        raise ValueError("tag must not be '.' or '..'")
    if "/" in normalized or "\\" in normalized:
        raise ValueError("tag must not contain path separators")
    if not TAG_PATTERN.fullmatch(normalized):
        raise ValueError(
            "tag must start with an alphanumeric character and contain only letters, numbers, '.', '_', or '-'"
        )
    return normalized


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


def _validate_metric_lengths(
    native_regions: Sequence[int],
    scores: Sequence[float],
    metrics: Mapping[str, Sequence[float]],
) -> Tuple[List[int], np.ndarray, Dict[str, np.ndarray]]:
    native, score_array = _validate_partition_inputs(native_regions, scores)
    metric_arrays = {}
    for name, values in metrics.items():
        metric_array = np.asarray(values, dtype=float).reshape(-1)
        if len(metric_array) != len(native):
            raise ValueError(
                f"metric length mismatch for {name}: {len(metric_array)} vs native region count {len(native)}"
            )
        metric_arrays[name] = metric_array
    return native, score_array, metric_arrays


def _validate_group_coverage(
    native_regions: Sequence[int],
    groups: Mapping[int, Sequence[int]],
) -> None:
    """Ensure group members exactly cover the scored native-region IDs."""
    expected = sorted(native_regions)
    members = []
    for group_id, group_members in groups.items():
        _validate_integral_id(group_id, "group IDs must be integers")
        normalized_members = [
            _validate_integral_id(member, "native region members must be integer IDs")
            for member in group_members
        ]
        if not normalized_members:
            raise ValueError(f"region group {int(group_id)} is empty")
        members.extend(normalized_members)

    duplicate_members = sorted({member for member in members if members.count(member) > 1})
    if duplicate_members:
        raise ValueError(f"region groups contain duplicate native region IDs: {duplicate_members}")

    observed = sorted(members)
    if observed == expected:
        return

    expected_set = set(expected)
    observed_set = set(observed)
    missing = sorted(expected_set - observed_set)
    extra = sorted(observed_set - expected_set)
    if missing:
        raise ValueError(f"region groups are missing native region IDs: {missing}")
    if extra:
        raise ValueError(f"region groups contain extra native region IDs: {extra}")
    raise ValueError("region groups do not exactly cover native_regions")


def write_region_design_outputs(
    output_root: str | Path,
    grid_dir: str | Path,
    tag: str,
    source_grid_file: str,
    native_regions: Sequence[int],
    groups: Mapping[int, Sequence[int]],
    scores: Sequence[float],
    metrics: Mapping[str, Sequence[float]],
    effective_weights: Mapping[str, float],
    mode: str,
) -> Dict[str, str]:
    """Write adaptive region-map JSON and diagnostic tables for one design."""
    validate_mode_inputs(mode)
    safe_tag = validate_output_tag(tag)
    native, score_array, metric_arrays = _validate_metric_lengths(native_regions, scores, metrics)
    _validate_group_coverage(native, groups)

    output_dir = Path(output_root) / "region_design" / safe_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_dir = Path(grid_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)

    region_map_path = grid_dir / f"region_map_grid3_adaptive_{safe_tag}.json"
    scores_path = output_dir / "region_scores.csv"
    groups_path = output_dir / "region_groups.csv"
    summary_path = output_dir / "region_design_summary.json"

    payload = build_region_map_payload(groups, source_grid_file=source_grid_file)
    region_map_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    metric_names = sorted(metric_arrays)
    with scores_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["native_region", "score"] + metric_names)
        writer.writeheader()
        for idx, native_region in enumerate(native):
            row = {"native_region": native_region, "score": float(score_array[idx])}
            for metric_name in metric_names:
                row[metric_name] = float(metric_arrays[metric_name][idx])
            writer.writerow(row)

    with groups_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["state_region", "native_regions", "n_native_regions"],
        )
        writer.writeheader()
        for state_region in sorted(groups):
            normalized_state_region = _validate_integral_id(state_region, "group IDs must be integers")
            members = [
                _validate_integral_id(member, "native region members must be integer IDs")
                for member in groups[state_region]
            ]
            writer.writerow(
                {
                    "state_region": normalized_state_region,
                    "native_regions": " ".join(str(member) for member in members),
                    "n_native_regions": len(members),
                }
            )

    summary = {
        "mode": str(mode).strip().lower(),
        "tag": safe_tag,
        "n_regions": len(groups),
        "n_native_regions": len(native),
        "effective_weights": {name: float(weight) for name, weight in effective_weights.items()},
        "region_map": str(region_map_path),
        "scores": str(scores_path),
        "groups": str(groups_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "region_map": str(region_map_path),
        "scores": str(scores_path),
        "groups": str(groups_path),
        "summary": str(summary_path),
    }


def load_config(path: str | Path) -> dict:
    """Load a FourDEnVar YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("config must contain a YAML mapping")
    return config


def build_from_metric_table(args: argparse.Namespace) -> Dict[str, str]:
    """Build and write an adaptive region map from a metric-table CSV."""
    validate_mode_inputs(args.mode, args.true_flux_path)
    config = load_config(args.config)
    native_regions, metrics = load_metric_table(args.metrics)
    scores, effective_weights = compute_region_scores(metrics, DEFAULT_WEIGHTS)
    groups = build_adaptive_groups(
        native_regions=native_regions,
        scores=scores,
        fine_regions=args.fine_regions,
        coarse_regions=args.coarse_regions,
    )

    workflow_dir = Path(str(config.get("workflow_dir", REPO_ROOT))).resolve()
    output_root = Path(str(config.get("output_dir", workflow_dir / "results"))).resolve()
    grid_dir = workflow_dir / "input_dir" / "grid"
    source_grid_file = str(
        config.get("prior_flux_grid_file", config.get("grid_file", "grid3_prior_coverage.nc"))
    )
    return write_region_design_outputs(
        output_root=output_root,
        grid_dir=grid_dir,
        tag=args.tag,
        source_grid_file=source_grid_file,
        native_regions=native_regions,
        groups=groups,
        scores=scores,
        metrics=metrics,
        effective_weights=effective_weights,
        mode=args.mode,
    )


def main() -> None:
    """Run the adaptive region-map builder from command-line inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--metrics", required=True, help="CSV with native_region and metric columns")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--fine-regions", type=int, default=20)
    parser.add_argument("--coarse-regions", type=int, default=8)
    parser.add_argument("--mode", choices=["assimilation", "osse-eval"], default="assimilation")
    parser.add_argument("--true-flux-path")
    created = build_from_metric_table(parser.parse_args())
    print(json.dumps(created, indent=2))


if __name__ == "__main__":
    main()
