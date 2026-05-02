"""Diagnose whether OSSE innovations and H(true-prior) have consistent signs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _json_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _paired(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def _correlation(a, b):
    a, b = _paired(a, b)
    if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    return _json_float(np.corrcoef(a, b)[0, 1])


def _cosine(a, b):
    a, b = _paired(a, b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return None
    return _json_float(np.dot(a, b) / denom)


def _sign_match(a, b):
    a, b = _paired(a, b)
    a_sign = np.sign(a)
    b_sign = np.sign(b)
    mask = (a_sign != 0.0) & (b_sign != 0.0)
    if not np.any(mask):
        return None, 0
    return _json_float(np.mean(a_sign[mask] == b_sign[mask])), int(np.sum(mask))


def compute_sign_convention_metrics(innovation, h_delta_truth, h_delta_posterior):
    truth_fraction, truth_pairs = _sign_match(h_delta_truth, innovation)
    post_fraction, post_pairs = _sign_match(h_delta_posterior, innovation)
    return {
        "truth_vs_innovation_correlation": _correlation(h_delta_truth, innovation),
        "truth_vs_innovation_cosine": _cosine(h_delta_truth, innovation),
        "truth_vs_innovation_sign_match_fraction": truth_fraction,
        "truth_vs_innovation_n_sign_pairs": truth_pairs,
        "posterior_vs_innovation_correlation": _correlation(h_delta_posterior, innovation),
        "posterior_vs_innovation_cosine": _cosine(h_delta_posterior, innovation),
        "posterior_vs_innovation_sign_match_fraction": post_fraction,
        "posterior_vs_innovation_n_sign_pairs": post_pairs,
    }


def _mean_metric(items, key):
    values = [item.get(key) for item in items if item.get(key) is not None]
    if not values:
        return None
    return _json_float(np.mean(values))


def summarize_sign_convention_cycles(cycles):
    cycles = list(cycles)
    n_both_align = sum(
        1
        for item in cycles
        if item.get("truth_vs_innovation_cosine") is not None
        and item.get("posterior_vs_innovation_cosine") is not None
        and item["truth_vs_innovation_cosine"] > 0.0
        and item["posterior_vs_innovation_cosine"] > 0.0
    )
    n_truth_better = sum(
        1
        for item in cycles
        if item.get("h_delta_truth_rmse_vs_innovation") is not None
        and item.get("h_delta_neg_truth_rmse_vs_innovation") is not None
        and item["h_delta_truth_rmse_vs_innovation"] < item["h_delta_neg_truth_rmse_vs_innovation"]
    )
    return {
        "n_cycles": len(cycles),
        "n_truth_and_posterior_both_align_innovation": int(n_both_align),
        "fraction_truth_and_posterior_both_align_innovation": float(n_both_align / len(cycles)) if cycles else 0.0,
        "n_truth_matches_innovation_better_than_negative_truth": int(n_truth_better),
        "fraction_truth_matches_innovation_better_than_negative_truth": float(n_truth_better / len(cycles)) if cycles else 0.0,
        "mean_truth_vs_innovation_cosine": _mean_metric(cycles, "truth_vs_innovation_cosine"),
        "mean_posterior_vs_innovation_cosine": _mean_metric(cycles, "posterior_vs_innovation_cosine"),
        "mean_truth_vs_innovation_sign_match_fraction": _mean_metric(
            cycles, "truth_vs_innovation_sign_match_fraction"
        ),
        "mean_posterior_vs_innovation_sign_match_fraction": _mean_metric(
            cycles, "posterior_vs_innovation_sign_match_fraction"
        ),
    }


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def ensure_regional_config(config):
    if config.get("region_map") is not None:
        return config
    from utils.regional_aggregation import get_regional_aggregation_config

    n_regions, region_map, region_areas = get_regional_aggregation_config(config)
    config = dict(config)
    config["n_regions"] = n_regions
    config["region_map"] = region_map
    config["region_areas"] = region_areas
    return config


def build_cycle_operator(config, cycle_idx):
    from fourdenvar.cycling_fourdenvar import (
        build_cycle_prior,
        build_late_temporal_cycle_operator,
        build_native_state_flux_for_cycle,
        build_region_shape_operator_for_cycle,
        compute_cycle_hours,
        extract_native_jacobian_for_cycle,
        get_jacobian_start_date,
        get_n_time_steps,
    )
    from fourdenvar.hourly_native_response import build_hourly_native_response_source_for_cycle
    from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix

    n_time_steps = get_n_time_steps(config)
    cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
    x_prior = build_cycle_prior(cycle_hours, config)
    shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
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
    n_stations = hourly_operator.shape[0] // len(cycle_hours)
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=cycle_hours,
        sub_daily_agg=config.get("sub_daily_agg", config.get("obs_agg", "3h")),
        n_stations=n_stations,
        reduction="sum",
    )
    return build_late_temporal_cycle_operator(hourly_operator, aggregation, shape_operator), x_prior


def build_truth_state(config, cycle_hours):
    from fourdenvar.cycling_fourdenvar import build_cycle_prior

    truth_config = ensure_regional_config(dict(config))
    truth_config["prior_flux"] = truth_config["true_flux_path"]
    truth_config["flux_scale"] = 1.0
    return build_cycle_prior(cycle_hours, truth_config)


def run_diagnostic(config_path, result_dir, cycle_idx):
    from fourdenvar.cycling_fourdenvar import compute_cycle_hours, get_n_time_steps

    config = ensure_regional_config(load_config(config_path))
    result_dir = Path(result_dir)
    h_cycle, x_prior = build_cycle_operator(config, cycle_idx)
    cycle_hours = compute_cycle_hours(cycle_idx, config, get_n_time_steps(config))
    x_truth = build_truth_state(config, cycle_hours)
    with xr.open_dataset(result_dir / f"cycle_{cycle_idx:03d}" / "posterior_flux.nc") as post_ds:
        x_post = post_ds["NEE"].load()
    with xr.open_dataset(result_dir / f"cycle_{cycle_idx:03d}" / "diagnostics.nc") as diag:
        y_obs = np.asarray(diag["y_obs"].values, dtype=float)
        y_prior = np.asarray(diag["y_prior"].values, dtype=float)
        y_posterior = np.asarray(diag["y_posterior"].values, dtype=float)

    delta_truth = np.asarray(x_truth.flux - x_prior.flux, dtype=float).reshape(-1)
    delta_post = np.asarray(x_post.transpose("time", "grid").values - x_prior.flux, dtype=float).reshape(-1)
    h_delta_truth = h_cycle @ delta_truth
    h_delta_post = h_cycle @ delta_post
    innovation = y_obs - y_prior
    metrics = compute_sign_convention_metrics(innovation, h_delta_truth, h_delta_post)
    metrics.update(
        {
            "cycle": f"cycle_{cycle_idx:03d}",
            "innovation_rmse": _json_float(np.sqrt(np.mean(innovation**2))),
            "posterior_residual_rmse": _json_float(np.sqrt(np.mean((y_obs - y_posterior) ** 2))),
            "h_delta_truth_rmse_vs_innovation": _json_float(np.sqrt(np.mean((h_delta_truth - innovation) ** 2))),
            "h_delta_neg_truth_rmse_vs_innovation": _json_float(np.sqrt(np.mean((-h_delta_truth - innovation) ** 2))),
        }
    )
    return metrics


def run_all_cycle_diagnostics(config_path, result_dir):
    result_dir = Path(result_dir)
    cycles = []
    for cycle_dir in sorted(result_dir.glob("cycle_*")):
        try:
            cycle_idx = int(cycle_dir.name.split("_")[-1])
        except ValueError:
            continue
        cycles.append(run_diagnostic(config_path, result_dir, cycle_idx))
    return {"summary": summarize_sign_convention_cycles(cycles), "cycles": cycles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--cycle", type=int, default=1)
    parser.add_argument("--all-cycles", action="store_true")
    parser.add_argument("--output-json")
    args = parser.parse_args()
    metrics = (
        run_all_cycle_diagnostics(args.config, args.result_dir)
        if args.all_cycles
        else run_diagnostic(args.config, args.result_dir, args.cycle)
    )
    output = (
        Path(args.output_json)
        if args.output_json
        else Path(args.result_dir)
        / "results"
        / ("sign_convention_all_cycles.json" if args.all_cycles else f"sign_convention_cycle_{args.cycle:03d}.json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
