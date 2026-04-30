"""Offline regional operator-sign diagnostic for redesigned OSSE results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def compute_sign_agreement(a, b) -> bool:
    """Return True only when both values are nonzero and have the same sign."""
    a_sign = _sign(a)
    b_sign = _sign(b)
    return bool(a_sign != 0 and b_sign != 0 and a_sign == b_sign)


def _sign(value) -> int:
    value = float(value)
    if not np.isfinite(value):
        return 0
    return int(np.sign(value))


def _json_number(value):
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _fraction(matches: Iterable[bool]) -> float:
    values = list(matches)
    if not values:
        return 0.0
    return float(sum(bool(value) for value in values) / len(values))


def _region_sensitivity_vector(sensitivity: np.ndarray, n_regions: int) -> np.ndarray:
    sensitivity = np.asarray(sensitivity, dtype=float)
    if sensitivity.ndim == 1:
        if sensitivity.shape[0] != n_regions:
            raise ValueError(
                f"Sensitivity length {sensitivity.shape[0]} does not match {n_regions} regions"
            )
        return sensitivity
    if sensitivity.ndim != 2:
        raise ValueError(f"Expected 1D or 2D sensitivity, got shape {sensitivity.shape}")
    if sensitivity.shape[1] == n_regions:
        return np.nansum(sensitivity, axis=0)
    if sensitivity.shape[0] == n_regions:
        return np.nansum(sensitivity, axis=1)
    raise ValueError(
        f"Sensitivity shape {sensitivity.shape} cannot be aligned with {n_regions} regions"
    )


def summarize_region_signs(
    sensitivity,
    truth_increment,
    posterior_increment,
    region_names=None,
) -> dict:
    """Summarize region-level signs and pairwise sign agreement fractions."""
    truth_increment = np.asarray(truth_increment, dtype=float).reshape(-1)
    posterior_increment = np.asarray(posterior_increment, dtype=float).reshape(-1)
    if truth_increment.shape != posterior_increment.shape:
        raise ValueError(
            "truth_increment and posterior_increment must have matching 1D shapes"
        )

    n_regions = truth_increment.size
    sensitivity_vector = _region_sensitivity_vector(np.asarray(sensitivity, dtype=float), n_regions)
    if region_names is None:
        region_names = [f"region_{idx}" for idx in range(n_regions)]
    if len(region_names) != n_regions:
        raise ValueError(f"Expected {n_regions} region names, got {len(region_names)}")

    regions = []
    truth_posterior_matches = []
    sensitivity_truth_matches = []
    sensitivity_posterior_matches = []

    for idx, name in enumerate(region_names):
        sens_value = float(sensitivity_vector[idx])
        truth_value = float(truth_increment[idx])
        post_value = float(posterior_increment[idx])
        truth_posterior_match = compute_sign_agreement(truth_value, post_value)
        sensitivity_truth_match = compute_sign_agreement(sens_value, truth_value)
        sensitivity_posterior_match = compute_sign_agreement(sens_value, post_value)

        truth_posterior_matches.append(truth_posterior_match)
        sensitivity_truth_matches.append(sensitivity_truth_match)
        sensitivity_posterior_matches.append(sensitivity_posterior_match)
        regions.append(
            {
                "region": str(name),
                "sensitivity": _json_number(sens_value),
                "truth_increment": _json_number(truth_value),
                "posterior_increment": _json_number(post_value),
                "sensitivity_sign": _sign(sens_value),
                "truth_sign": _sign(truth_value),
                "posterior_sign": _sign(post_value),
                "truth_posterior_sign_match": truth_posterior_match,
                "sensitivity_truth_sign_match": sensitivity_truth_match,
                "sensitivity_posterior_sign_match": sensitivity_posterior_match,
            }
        )

    return {
        "regions": regions,
        "counts": {
            "regions": int(n_regions),
            "nonzero_truth_posterior_pairs": int(
                sum(
                    _sign(truth_increment[idx]) != 0 and _sign(posterior_increment[idx]) != 0
                    for idx in range(n_regions)
                )
            ),
        },
        "sign_match_fraction_truth_vs_posterior": _fraction(truth_posterior_matches),
        "sign_match_fraction_sensitivity_vs_truth": _fraction(sensitivity_truth_matches),
        "sign_match_fraction_sensitivity_vs_posterior": _fraction(sensitivity_posterior_matches),
    }


def load_config(path: Path) -> dict:
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _data_var(dataset, preferred=("NEE", "flux")):
    for name in preferred:
        if name in dataset.data_vars:
            return dataset[name]
    if not dataset.data_vars:
        raise ValueError("Dataset has no data variables")
    return next(iter(dataset.data_vars.values()))


def _find_region_dim(data_array) -> str:
    region_names = {"region", "regions", "grid", "n_region", "n_regions"}
    matching_dims = [dim for dim in data_array.dims if str(dim).lower() in region_names]
    if len(matching_dims) == 1:
        return matching_dims[0]
    if len(matching_dims) > 1:
        raise ValueError(f"Ambiguous regional dimensions in {data_array.dims}")
    if data_array.ndim == 1:
        return data_array.dims[0]
    raise ValueError(
        f"Could not identify regional dimension in {data_array.dims}; "
        "expected one of region, regions, grid, n_region, or n_regions"
    )


def _resolve_grid_path(config: dict) -> Path:
    grid_file = config.get("grid_file")
    if not grid_file:
        raise ValueError("Spatial flux products require config['grid_file'] for regional aggregation")
    grid_path = Path(grid_file)
    if grid_path.is_absolute():
        return grid_path
    return Path(config.get("input_dir", ".")) / "grid" / grid_path


def _resolve_region_map_path(config: dict) -> Path | None:
    region_map_file = config.get("region_map_file")
    if not region_map_file:
        return None
    region_map_path = Path(region_map_file)
    if region_map_path.is_absolute():
        return region_map_path
    workflow_candidate = Path(config.get("workflow_dir", ".")) / region_map_path
    if workflow_candidate.exists():
        return workflow_candidate
    return Path(config.get("input_dir", ".")) / region_map_path


def _load_target_region_members(config: dict, native_region_ids: np.ndarray) -> list[list[int]]:
    import json

    native_region_ids = np.asarray(native_region_ids, dtype=int)
    region_map_path = _resolve_region_map_path(config)
    if region_map_path is None or not region_map_path.exists():
        return [[int(region_id)] for region_id in sorted(native_region_ids)]

    with region_map_path.open("r", encoding="utf-8") as handle:
        region_data = json.load(handle)
    region_map = region_data.get("region_map", {})
    if not region_map:
        return [[int(region_id)] for region_id in sorted(native_region_ids)]

    declared_index_space = str(region_data.get("index_space", "")).strip().lower()
    max_member = max(int(member) for members in region_map.values() for member in members)
    if declared_index_space == "native_region" or max_member <= int(np.max(native_region_ids)):
        return [[int(member) for member in region_map[str(region_id)]] for region_id in sorted(map(int, region_map))]
    raise ValueError(
        f"Unsupported region_map_file for spatial flux aggregation: {region_map_path}. "
        "Expected native_region members."
    )


def _aggregate_spatial_flux_to_regions(data_array, config: dict) -> np.ndarray:
    import xarray as xr

    if config is None:
        raise ValueError(
            f"Spatial flux product {data_array.dims} needs config for grid_file/region_map_file aggregation"
        )
    if "lat" not in data_array.dims or "lon" not in data_array.dims:
        raise ValueError(f"Expected lat/lon spatial dimensions, got {data_array.dims}")

    grid_path = _resolve_grid_path(config)
    if not grid_path.exists():
        raise FileNotFoundError(f"Grid file not found for spatial aggregation: {grid_path}")

    with xr.open_dataset(grid_path) as grid:
        if "regidx" not in grid:
            raise ValueError(f"Grid file lacks regidx variable: {grid_path}")
        regidx = np.asarray(grid["regidx"].values)
        land = np.asarray(grid["land"].values) == 1 if "land" in grid else np.isfinite(regidx)

    spatial = data_array.transpose(..., "lat", "lon")
    values = np.asarray(spatial.values, dtype=float).reshape((-1, spatial.sizes["lat"], spatial.sizes["lon"]))
    if values.shape[1:] != regidx.shape:
        raise ValueError(
            f"Flux spatial shape {values.shape[1:]} does not match grid regidx shape {regidx.shape}"
        )

    native_region_ids = np.unique(regidx[np.isfinite(regidx) & land]).astype(int)
    target_members = _load_target_region_members(config, native_region_ids)
    method = str(config.get("flux_aggregation_method", "sum")).lower()
    regional = np.zeros((values.shape[0], len(target_members)), dtype=float)
    for idx, members in enumerate(target_members):
        mask = np.isin(regidx, members) & land
        if not np.any(mask):
            regional[:, idx] = np.nan
        elif method == "mean":
            regional[:, idx] = np.nanmean(values[:, mask], axis=1)
        elif method == "sum":
            regional[:, idx] = np.nansum(values[:, mask], axis=1)
        else:
            raise ValueError(f"Unsupported flux_aggregation_method: {method}")
    return np.nanmean(regional, axis=0)


def _mean_region_flux(path: Path, config: dict | None = None) -> np.ndarray:
    import xarray as xr

    with xr.open_dataset(path) as dataset:
        data_array = _data_var(dataset)
        try:
            region_dim = _find_region_dim(data_array)
        except ValueError:
            return _aggregate_spatial_flux_to_regions(data_array, config)
        non_region_dims = [dim for dim in data_array.dims if dim != region_dim]
        if non_region_dims:
            data_array = data_array.mean(dim=non_region_dims, skipna=True)
        return np.asarray(data_array.transpose(region_dim).values, dtype=float).reshape(-1)


def discover_increment_inputs(result_dir: Path) -> tuple[Path, Path, Path]:
    search_roots = [result_dir, result_dir / "results"]
    candidates = {
        "prior": ("prior_flux_monthly_reg.nc", "prior_flux_reg.nc", "prior_flux.nc"),
        "true": ("true_flux_monthly_reg.nc", "true_flux_reg.nc", "true_flux.nc"),
        "posterior": (
            "post_flux_monthly_reg.nc",
            "post_flux_reg.nc",
            "post_flux_combined.nc",
            "posterior_flux.nc",
        ),
    }
    resolved = {}
    for role, names in candidates.items():
        path = _first_existing(root / name for root in search_roots for name in names)
        if path is None:
            raise FileNotFoundError(
                f"Could not find {role} flux product in {result_dir}. "
                f"Tried: {', '.join(names)}"
            )
        resolved[role] = path
    return resolved["prior"], resolved["true"], resolved["posterior"]


def load_region_increments(result_dir: Path, config: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    prior_path, true_path, posterior_path = discover_increment_inputs(result_dir)
    prior = _mean_region_flux(prior_path, config)
    truth = _mean_region_flux(true_path, config)
    posterior = _mean_region_flux(posterior_path, config)
    if prior.shape != truth.shape or prior.shape != posterior.shape:
        raise ValueError(
            "Prior, truth, and posterior regional flux products must have matching shapes: "
            f"prior={prior.shape}, truth={truth.shape}, posterior={posterior.shape}"
        )
    return truth - prior, posterior - prior


def load_region_names(config: dict, n_regions: int) -> list[str]:
    region_names = config.get("region_names")
    if region_names is not None:
        if len(region_names) != n_regions:
            raise ValueError(f"Expected {n_regions} region_names, got {len(region_names)}")
        return [str(name) for name in region_names]
    return [f"region_{idx}" for idx in range(n_regions)]


def load_saved_operator_sensitivity(result_dir: Path, n_regions: int) -> np.ndarray | None:
    import xarray as xr

    candidates = [
        result_dir / "region_operator_sensitivity.nc",
        result_dir / "results" / "region_operator_sensitivity.nc",
        result_dir / "operator_sensitivity.npy",
        result_dir / "results" / "operator_sensitivity.npy",
    ]
    path = _first_existing(candidates)
    if path is None:
        return None
    if path.suffix == ".npy":
        return np.load(path)
    with xr.open_dataset(path) as dataset:
        return np.asarray(_data_var(dataset, preferred=("sensitivity", "operator")).values, dtype=float)


def compute_operator_sensitivity_from_runtime_path(config: dict, n_regions: int) -> np.ndarray:
    from fourdenvar.cycling_fourdenvar import (
        build_late_temporal_cycle_operator,
        build_cycle_prior,
        build_native_state_flux_for_cycle,
        build_region_shape_operator_for_cycle,
        compute_cycle_hours,
        extract_native_jacobian_for_cycle,
        get_jacobian_start_date,
        get_n_time_steps,
    )
    from fourdenvar.hourly_native_response import build_hourly_native_response_source_for_cycle
    from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix
    from utils.regional_aggregation import get_regional_aggregation_config

    if config.get("region_map") is None:
        loaded_n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        config["n_regions"] = loaded_n_regions
        config["region_map"] = region_map
        config["region_areas"] = region_areas

    n_time_steps = get_n_time_steps(config)
    cycle_hours = compute_cycle_hours(int(config.get("diagnostic_cycle", 1)), config, n_time_steps)
    x_prior = build_cycle_prior(cycle_hours, config)
    shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
    n_state_cols = shape_operator.shape[1]
    native_state_flux = build_native_state_flux_for_cycle(
        x_prior=x_prior,
        cycle_hours=cycle_hours,
        config=config,
        region_shape_operator=shape_operator,
    )
    hourly_operator = build_hourly_native_response_source_for_cycle(
        config=config,
        cycle_hours=cycle_hours,
        jacobian_start_date=get_jacobian_start_date(config),
        native_state_flux=native_state_flux,
        state_times=np.asarray(x_prior.time_coords, dtype="datetime64[ns]"),
        dilution_dir=config.get("dilution_dir"),
    )
    hourly_operator = np.asarray(hourly_operator, dtype=float)
    h_full_hourly = np.zeros(
        (
            max(cycle_hours),
            hourly_operator.shape[1],
            hourly_operator.shape[2],
            hourly_operator.shape[3],
        ),
        dtype=float,
    )
    for obs_idx, cycle_hour in enumerate(cycle_hours):
        h_full_hourly[cycle_hour - 1, :, :, :] = hourly_operator[obs_idx]
    hourly_operator = extract_native_jacobian_for_cycle(h_full_hourly, cycle_hours, config)
    n_hourly_obs = len(cycle_hours)
    n_stations = hourly_operator.shape[0] // n_hourly_obs
    observation_aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=cycle_hours[:n_hourly_obs],
        sub_daily_agg=config.get("sub_daily_agg", config.get("obs_agg", "3h")),
        n_stations=n_stations,
        reduction=config.get("obs_aggregation_reduction", "sum"),
    )
    operator = build_late_temporal_cycle_operator(
        hourly_operator,
        observation_aggregation,
        shape_operator,
    )
    if operator.shape[1] == n_regions:
        return np.nansum(operator, axis=0)
    if n_state_cols % n_regions == 0:
        return np.nansum(operator.reshape(operator.shape[0], -1, n_regions), axis=(0, 1))
    raise ValueError(
        f"Built operator has {operator.shape[1]} columns, not compatible with {n_regions} regions"
    )


def compute_operator_sensitivity(config: dict, result_dir: Path, n_regions: int) -> np.ndarray:
    saved = load_saved_operator_sensitivity(result_dir, n_regions)
    if saved is not None:
        return saved
    try:
        return compute_operator_sensitivity_from_runtime_path(config, n_regions)
    except Exception as exc:
        raise RuntimeError(
            "Could not compute operator sensitivity. Provide a saved "
            "region_operator_sensitivity.nc/operator_sensitivity.npy product, or ensure the "
            "config can run the hourly-native FourDEnVar operator path."
        ) from exc


def write_summary_json(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_summary_png(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = summary["regions"]
    labels = [item["region"] for item in regions]
    x = np.arange(len(labels))
    width = 0.25
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.35), 4.5))
    ax.bar(x - width, [item["sensitivity_sign"] for item in regions], width, label="operator")
    ax.bar(x, [item["truth_sign"] for item in regions], width, label="truth increment")
    ax.bar(x + width, [item["posterior_sign"] for item in regions], width, label="posterior increment")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Sign")
    ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90 if len(labels) > 12 else 0)
    ax.set_title("Regional operator and increment signs")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_diagnostic(config_path: Path, result_dir: Path) -> dict:
    config = load_config(config_path)
    truth_increment, posterior_increment = load_region_increments(result_dir, config)
    region_names = load_region_names(config, truth_increment.size)
    sensitivity = compute_operator_sensitivity(config, result_dir, truth_increment.size)
    summary = summarize_region_signs(
        sensitivity=sensitivity,
        truth_increment=truth_increment,
        posterior_increment=posterior_increment,
        region_names=region_names,
    )
    output_dir = result_dir / "results"
    write_summary_json(summary, output_dir / "region_operator_sign_diagnostics.json")
    write_summary_png(summary, output_dir / "region_operator_sign_diagnostics.png")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose regional operator/truth/posterior increment sign agreement."
    )
    parser.add_argument("--config", required=True, type=Path, help="Redesigned OSSE YAML config")
    parser.add_argument("--result-dir", required=True, type=Path, help="Run result directory")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_diagnostic(args.config, args.result_dir)
    print(
        "Wrote operator sign diagnostics for "
        f"{summary['counts']['regions']} regions under {args.result_dir / 'results'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
