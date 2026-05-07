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
import xarray as xr
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_WEIGHTS = {
    "sensitivity": 0.45,
    "prior_flux": 0.25,
    "prior_variability": 0.15,
    "prior_uncertainty": 0.10,
    "coverage": 0.05,
}
DEFAULT_GROUPING_WEIGHTS = {
    "landcover": 0.45,
    "footprint": 0.30,
    "prior_flux": 0.15,
    "space": 0.10,
}
DEFAULT_LANDCOVER_VARS = [
    "EBF",
    "ENF",
    "cropland",
    "dairy",
    "sheep_beef",
    "ungrazed",
    "water",
    "wetland",
    "settlements",
    "coast",
    "other",
    "shrub",
]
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


def _as_feature_array(value, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain finite feature values")
    return array


def _cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 and right_norm == 0.0:
        return 0.0
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    similarity = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - max(-1.0, min(1.0, similarity))


def _scalar_range(values: Mapping[int, float] | None) -> float:
    if not values:
        return 1.0
    finite_values = [float(value) for value in values.values() if np.isfinite(float(value))]
    if not finite_values:
        return 1.0
    value_range = max(finite_values) - min(finite_values)
    return value_range if value_range > 0.0 else 1.0


def _group_centroid(group: Sequence[int], features: Mapping[int, np.ndarray]) -> np.ndarray:
    return np.mean([features[region] for region in group], axis=0)


def _group_scalar_mean(group: Sequence[int], values: Mapping[int, float] | None) -> float:
    if not values:
        return 0.0
    return float(np.mean([float(values.get(region, 0.0)) for region in group]))


def _assign_to_landcover_groups(
    members: Sequence[int],
    landcover_features: Mapping[int, np.ndarray],
    footprint_features: Mapping[int, np.ndarray] | None,
    prior_flux: Mapping[int, float] | None,
    coarse_regions: int,
    weights: Mapping[str, float],
) -> List[List[int]]:
    unassigned = list(members)
    seed_regions = []
    seen_landcover_classes = set()
    for region in members:
        landcover_class = int(np.argmax(landcover_features[region]))
        if landcover_class in seen_landcover_classes:
            continue
        seed_regions.append(region)
        seen_landcover_classes.add(landcover_class)
        if len(seed_regions) == coarse_regions:
            break
    for region in members:
        if len(seed_regions) == coarse_regions:
            break
        if region not in seed_regions:
            seed_regions.append(region)

    buckets: List[List[int]] = [[region] for region in seed_regions]
    unassigned = [region for region in unassigned if region not in seed_regions]
    max_bucket_size = int(np.ceil(len(members) / float(coarse_regions)))
    footprint_range = _scalar_range(
        {
            region: float(np.linalg.norm(feature))
            for region, feature in (footprint_features or {}).items()
        }
    )
    prior_flux_range = _scalar_range(prior_flux)
    space_range = max(max(members) - min(members), 1)

    for region in unassigned:
        best_idx = None
        best_cost = None
        for idx, bucket in enumerate(buckets):
            if len(bucket) >= max_bucket_size:
                continue

            landcover_cost = _cosine_distance(
                landcover_features[region],
                _group_centroid(bucket, landcover_features),
            )

            footprint_cost = 0.0
            if footprint_features:
                footprint_cost = _cosine_distance(
                    footprint_features[region],
                    _group_centroid(bucket, footprint_features),
                )

            flux_cost = 0.0
            if prior_flux:
                flux_cost = abs(float(prior_flux.get(region, 0.0)) - _group_scalar_mean(bucket, prior_flux))
                flux_cost /= prior_flux_range

            space_cost = abs(float(region) - _group_scalar_mean(bucket, {member: float(member) for member in members}))
            space_cost /= float(space_range)

            cost = (
                float(weights.get("landcover", 0.0)) * landcover_cost
                + float(weights.get("footprint", 0.0)) * footprint_cost / footprint_range
                + float(weights.get("prior_flux", 0.0)) * flux_cost
                + float(weights.get("space", 0.0)) * space_cost
            )
            if best_cost is None or cost < best_cost or (cost == best_cost and idx < best_idx):
                best_idx = idx
                best_cost = cost
        if best_idx is None:
            best_idx = min(range(len(buckets)), key=lambda idx: (len(buckets[idx]), idx))
        buckets[best_idx].append(region)

    return [sorted(bucket) for bucket in buckets if bucket]


def build_landcover_footprint_groups(
    native_regions: Sequence[int],
    scores: Sequence[float],
    fine_regions: int,
    coarse_regions: int,
    landcover_profiles: Mapping[int, Sequence[float]],
    footprint_features: Mapping[int, Sequence[float]] | None = None,
    prior_flux: Mapping[int, float] | None = None,
    weights: Mapping[str, float] | None = None,
) -> Dict[int, List[int]]:
    """Select fine regions, then group remaining regions by landcover-first similarity."""
    native, score_array = _validate_partition_inputs(native_regions, scores)
    fine_regions = int(fine_regions)
    coarse_regions = int(coarse_regions)
    if fine_regions < 0:
        raise ValueError("fine_regions must be >= 0")
    if coarse_regions < 1:
        raise ValueError("coarse_regions must be >= 1")
    if fine_regions >= len(native):
        raise ValueError("fine_regions must be smaller than the number of native regions")

    landcover_features = {
        region: _as_feature_array(landcover_profiles[region], "landcover profiles")
        for region in native
    }
    footprint_arrays = None
    if footprint_features is not None:
        footprint_arrays = {
            region: _as_feature_array(footprint_features[region], "footprint features")
            for region in native
        }
    flux_values = None
    if prior_flux is not None:
        flux_values = {region: float(prior_flux[region]) for region in native}

    ordered_indices = sorted(range(len(native)), key=lambda idx: (-score_array[idx], native[idx]))
    fine_indices = set(ordered_indices[:fine_regions])
    groups: Dict[int, List[int]] = {}
    next_group_id = 0
    for idx in ordered_indices[:fine_regions]:
        groups[next_group_id] = [native[idx]]
        next_group_id += 1

    coarse_members = [
        native[idx]
        for idx in sorted(
            (idx for idx in range(len(native)) if idx not in fine_indices),
            key=lambda idx: (tuple(-landcover_features[native[idx]]), native[idx]),
        )
    ]
    grouping_weights = dict(DEFAULT_GROUPING_WEIGHTS if weights is None else weights)
    coarse_buckets = _assign_to_landcover_groups(
        coarse_members,
        landcover_features=landcover_features,
        footprint_features=footprint_arrays,
        prior_flux=flux_values,
        coarse_regions=coarse_regions,
        weights=grouping_weights,
    )
    for bucket in coarse_buckets:
        groups[next_group_id] = bucket
        next_group_id += 1
    return groups


def load_landcover_profiles_from_grid(
    grid_path: str | Path,
    native_regions: Sequence[int],
    landcover_vars: Sequence[str] | None = None,
) -> Dict[int, List[float]]:
    """Build area-weighted landcover composition vectors for native regions."""
    with xr.open_dataset(grid_path) as dataset:
        if "regidx" not in dataset:
            raise ValueError("grid file must contain regidx")
        if landcover_vars is None:
            landcover_vars = [name for name in DEFAULT_LANDCOVER_VARS if name in dataset]
            if not landcover_vars:
                raise ValueError("grid file contains no supported landcover fields")
        landcover_vars = list(landcover_vars)
        missing_vars = [name for name in landcover_vars if name not in dataset]
        if missing_vars:
            raise ValueError(f"grid file is missing landcover fields: {missing_vars}")

        regidx = np.asarray(dataset["regidx"].values)
        if "land" in dataset:
            land_mask = np.asarray(dataset["land"].values) == 1
        else:
            land_mask = np.isfinite(regidx)
        if "area" in dataset:
            area = np.asarray(dataset["area"].values, dtype=float)
        else:
            area = np.ones(regidx.shape, dtype=float)

        landcover_arrays = [
            np.asarray(dataset[name].values, dtype=float)
            for name in landcover_vars
        ]

    profiles: Dict[int, List[float]] = {}
    for native_region in native_regions:
        region = _validate_integral_id(native_region, "native_regions must contain integer IDs")
        mask = (regidx == region) & land_mask & np.isfinite(area)
        if not np.any(mask):
            raise ValueError(f"native region {region} has no land cells in grid file")
        weights = area[mask]
        total_weight = float(np.sum(weights))
        if total_weight <= 0.0:
            raise ValueError(f"native region {region} has non-positive total area")
        fractions = [
            float(np.sum(values[mask] * weights) / total_weight)
            for values in landcover_arrays
        ]
        fraction_sum = sum(fractions)
        if fraction_sum > 0.0:
            fractions = [value / fraction_sum for value in fractions]
        profiles[region] = fractions
    return profiles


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
    workflow_dir = Path(str(config.get("workflow_dir", REPO_ROOT))).resolve()
    output_root = Path(str(config.get("output_dir", workflow_dir / "results"))).resolve()
    grid_dir = workflow_dir / "input_dir" / "grid"
    source_grid_file = str(
        config.get("prior_flux_grid_file", config.get("grid_file", "grid3_prior_coverage.nc"))
    )
    grouping = str(getattr(args, "coarse_grouping", "round-robin")).strip().lower()
    if grouping == "round-robin":
        groups = build_adaptive_groups(
            native_regions=native_regions,
            scores=scores,
            fine_regions=args.fine_regions,
            coarse_regions=args.coarse_regions,
        )
    elif grouping == "landcover-footprint":
        landcover_profiles = load_landcover_profiles_from_grid(
            grid_dir / source_grid_file,
            native_regions=native_regions,
        )
        footprint_features = None
        if "sensitivity" in metrics:
            footprint_features = {
                region: [float(metrics["sensitivity"][idx])]
                for idx, region in enumerate(native_regions)
            }
        footprint_metric_names = sorted(name for name in metrics if name.startswith("footprint_"))
        if footprint_metric_names:
            footprint_features = {
                region: [
                    float(metrics[metric_name][idx])
                    for metric_name in footprint_metric_names
                ]
                for idx, region in enumerate(native_regions)
            }
        prior_flux = None
        if "prior_flux" in metrics:
            prior_flux = {
                region: float(metrics["prior_flux"][idx])
                for idx, region in enumerate(native_regions)
            }
        groups = build_landcover_footprint_groups(
            native_regions=native_regions,
            scores=scores,
            fine_regions=args.fine_regions,
            coarse_regions=args.coarse_regions,
            landcover_profiles=landcover_profiles,
            footprint_features=footprint_features,
            prior_flux=prior_flux,
        )
    else:
        raise ValueError("coarse_grouping must be 'round-robin' or 'landcover-footprint'")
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
    parser.add_argument(
        "--coarse-grouping",
        choices=["round-robin", "landcover-footprint"],
        default="round-robin",
    )
    parser.add_argument("--mode", choices=["assimilation", "osse-eval"], default="assimilation")
    parser.add_argument("--true-flux-path")
    created = build_from_metric_table(parser.parse_args())
    print(json.dumps(created, indent=2))


if __name__ == "__main__":
    main()
