"""Cycle-level observation-fit and flux-direction alignment diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
import yaml


def _json_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _rmse(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return None
    return _json_float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


def _cosine(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return None
    return _json_float(np.dot(a, b) / denom)


def _sign_match_fraction(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a_sign = np.sign(a)
    b_sign = np.sign(b)
    mask = np.isfinite(a) & np.isfinite(b) & (a_sign != 0.0) & (b_sign != 0.0)
    if not np.any(mask):
        return None, 0
    return _json_float(np.mean(a_sign[mask] == b_sign[mask])), int(np.sum(mask))


def compute_cycle_alignment_metrics(y_obs, y_prior, y_post, truth_increment, posterior_increment):
    obs_prior_rmse = _rmse(y_obs, y_prior)
    obs_post_rmse = _rmse(y_obs, y_post)
    sign_fraction, n_pairs = _sign_match_fraction(truth_increment, posterior_increment)
    improvement = None
    if obs_prior_rmse is not None and obs_post_rmse is not None:
        improvement = _json_float(obs_prior_rmse - obs_post_rmse)
    return {
        "obs_prior_rmse": obs_prior_rmse,
        "obs_post_rmse": obs_post_rmse,
        "obs_rmse_improvement": improvement,
        "flux_cosine": _cosine(truth_increment, posterior_increment),
        "flux_sign_match_fraction": sign_fraction,
        "n_flux_pairs": n_pairs,
    }


def compute_cycle_alignment_from_fluxes(y_obs, y_prior, y_post, prior_flux, truth_flux, posterior_flux):
    truth_increment = np.asarray(truth_flux, dtype=float) - np.asarray(prior_flux, dtype=float)
    posterior_increment = np.asarray(posterior_flux, dtype=float) - np.asarray(prior_flux, dtype=float)
    return compute_cycle_alignment_metrics(
        y_obs,
        y_prior,
        y_post,
        truth_increment,
        posterior_increment,
    )


def summarize_alignment(cycles):
    cycles = list(cycles)
    n_bad = sum(
        1
        for item in cycles
        if item.get("obs_rmse_improvement") is not None
        and item.get("flux_cosine") is not None
        and item["obs_rmse_improvement"] > 0.0
        and item["flux_cosine"] < 0.0
    )
    return {
        "n_cycles": len(cycles),
        "n_obs_improved_flux_negative": int(n_bad),
        "fraction_obs_improved_flux_negative": float(n_bad / len(cycles)) if cycles else 0.0,
        "mean_obs_rmse_improvement": _mean_metric(cycles, "obs_rmse_improvement"),
        "mean_flux_cosine": _mean_metric(cycles, "flux_cosine"),
        "mean_flux_sign_match_fraction": _mean_metric(cycles, "flux_sign_match_fraction"),
    }


def _mean_metric(items, key):
    values = [item.get(key) for item in items if item.get(key) is not None]
    if not values:
        return None
    return _json_float(np.mean(values))


def _load_first_var(path, preferred):
    with xr.open_dataset(path) as ds:
        for name in preferred:
            if name in ds:
                return ds[name].load()
        raise ValueError(f"None of {preferred} found in {path}")


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_grid(config):
    grid_file = Path(config["grid_file"])
    if not grid_file.is_absolute():
        grid_file = Path(config["input_dir"]) / "grid" / grid_file
    return xr.open_dataset(grid_file)


def ensure_region_map(config):
    if "region_map" in config:
        return config
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from utils.regional_aggregation import get_regional_aggregation_config

    n_regions, region_map, region_areas = get_regional_aggregation_config(config)
    config = dict(config)
    config["n_regions"] = n_regions
    config["region_map"] = region_map
    config["region_areas"] = region_areas
    return config


def regionalize_flux(flux, config, grid):
    flux = flux.load()
    if "grid" in flux.dims:
        return flux.transpose("time", "grid") if "time" in flux.dims else flux
    if "lat" not in flux.dims or "lon" not in flux.dims:
        raise ValueError(f"Cannot regionalize flux with dims {flux.dims}")

    spatial = flux.transpose("time", "lat", "lon") if "time" in flux.dims else flux.expand_dims(time=[0])
    values = np.asarray(spatial.values, dtype=float)
    regidx = np.asarray(grid["regidx"].values)
    land = np.asarray(grid["land"].values) == 1 if "land" in grid else np.isfinite(regidx)
    if values.shape[1:] != regidx.shape:
        raise ValueError(f"Flux spatial shape {values.shape[1:]} does not match grid regidx shape {regidx.shape}")

    method = str(config.get("flux_aggregation_method", "sum")).lower()
    region_map = config["region_map"]
    sorted_region_ids = sorted(region_map)
    out = np.zeros((values.shape[0], len(sorted_region_ids)), dtype=float)
    for out_idx, region_id in enumerate(sorted_region_ids):
        members = np.asarray(region_map[region_id], dtype=int)
        mask = np.isin(regidx, members) & land
        if method == "mean":
            out[:, out_idx] = np.nanmean(values[:, mask], axis=1)
        elif method == "sum":
            out[:, out_idx] = np.nansum(values[:, mask], axis=1)
        else:
            raise ValueError(f"Unsupported flux_aggregation_method: {method}")
    return xr.DataArray(
        out,
        dims=("time", "grid"),
        coords={"time": spatial["time"].values, "grid": np.arange(len(sorted_region_ids))},
    )


def _cycle_truth_increment(cycle_flux, truth_regional, prior_regional):
    times = cycle_flux["time"].values
    truth = truth_regional.sel(time=times, method="nearest")
    prior = prior_regional.sel(time=times, method="nearest")
    if cycle_flux.dims != truth.dims:
        truth = truth.transpose(*cycle_flux.dims)
        prior = prior.transpose(*cycle_flux.dims)
    return np.asarray((truth - prior).values, dtype=float)


def analyze_result_dir(result_dir, config=None):
    result_dir = Path(result_dir)
    config = ensure_region_map(config or {})
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from fourdenvar.cycling_fourdenvar import (
        build_cycle_prior,
        build_cycle_prior_from_posterior,
        compute_cycle_hours,
        get_n_time_steps,
    )

    truth_config = dict(config)
    truth_config["prior_flux"] = truth_config["true_flux_path"]
    truth_config["flux_scale"] = 1.0

    cycle_summaries = []
    previous_posterior = None
    for cycle_dir in sorted(result_dir.glob("cycle_*")):
        diag_path = cycle_dir / "diagnostics.nc"
        post_path = cycle_dir / "posterior_flux.nc"
        if not diag_path.exists() or not post_path.exists():
            continue
        try:
            cycle_idx = int(cycle_dir.name.split("_")[-1])
        except ValueError:
            continue
        cycle_hours = compute_cycle_hours(cycle_idx, config, get_n_time_steps(config))
        with xr.open_dataset(diag_path) as diag:
            y_obs = diag["y_obs"].values
            y_prior = diag["y_prior"].values
            y_post = diag["y_posterior"].values
        post_flux = _load_first_var(post_path, ("NEE", "flux"))

        if previous_posterior is None:
            x_prior = build_cycle_prior(cycle_hours, config)
        else:
            x_prior = build_cycle_prior_from_posterior(cycle_hours, previous_posterior, config)
        x_truth = build_cycle_prior(cycle_hours, truth_config)
        posterior_values = np.asarray(post_flux.transpose("time", "grid").values, dtype=float)
        metrics = compute_cycle_alignment_from_fluxes(
            y_obs,
            y_prior,
            y_post,
            x_prior.flux,
            x_truth.flux,
            posterior_values,
        )
        metrics["cycle"] = cycle_dir.name
        cycle_summaries.append(metrics)
        previous_posterior = {
            "flux": posterior_values.copy(),
            "cycle_hours": cycle_hours,
            "time_coords": np.asarray(post_flux["time"].values).copy(),
        }
    return {"summary": summarize_alignment(cycle_summaries), "cycles": cycle_summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-json")
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    payload = analyze_result_dir(result_dir, load_config(args.config))
    output = Path(args.output_json) if args.output_json else result_dir / "results" / "cycle_alignment_diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
