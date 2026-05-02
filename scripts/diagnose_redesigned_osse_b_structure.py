"""Diagnose whether the redesigned OSSE B/state structure drives wrong flux modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_redesigned_osse_sign_convention import (  # noqa: E402
    _json_float,
    build_cycle_operator,
    build_truth_state,
    ensure_regional_config,
    load_config,
)


def _paired(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def cosine(a, b):
    a, b = _paired(a, b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return None
    return _json_float(np.dot(a, b) / denom)


def sign_match_fraction(a, b):
    a, b = _paired(a, b)
    a_sign = np.sign(a)
    b_sign = np.sign(b)
    mask = (a_sign != 0.0) & (b_sign != 0.0)
    if not np.any(mask):
        return None
    return _json_float(np.mean(a_sign[mask] == b_sign[mask]))


def effective_rank(eigenvalues):
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvalues = eigenvalues[np.isfinite(eigenvalues) & (eigenvalues > 0.0)]
    if eigenvalues.size == 0:
        return None
    return _json_float((np.sum(eigenvalues) ** 2) / np.sum(eigenvalues**2))


def pairwise_haversine_km(coords):
    coords = np.asarray(coords, dtype=float)
    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * (2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def spatial_correlation_matrix(coords, corr_len_km):
    if corr_len_km is None or corr_len_km <= 0:
        return np.eye(len(coords))
    return np.exp(-(pairwise_haversine_km(coords) / float(corr_len_km)))


def _offdiag_values(matrix):
    matrix = np.asarray(matrix, dtype=float)
    return matrix[np.triu_indices(matrix.shape[0], 1)]


def compare_spatial_correlation_matrices(pseudo_coords, physical_coords, corr_len_km):
    pseudo = spatial_correlation_matrix(pseudo_coords, corr_len_km)
    physical = spatial_correlation_matrix(physical_coords, corr_len_km)
    p = _offdiag_values(pseudo)
    q = _offdiag_values(physical)
    corr = None
    if p.size >= 2 and np.std(p) > 0.0 and np.std(q) > 0.0:
        corr = _json_float(np.corrcoef(p, q)[0, 1])
    eig_p = np.linalg.eigvalsh(pseudo)
    eig_q = np.linalg.eigvalsh(physical)
    return {
        "n_regions": int(len(pseudo_coords)),
        "offdiag_correlation": corr,
        "offdiag_rmse": _json_float(np.sqrt(np.mean((p - q) ** 2))),
        "pseudo_offdiag_mean": _json_float(np.mean(p)),
        "physical_offdiag_mean": _json_float(np.mean(q)),
        "pseudo_offdiag_min": _json_float(np.min(p)),
        "physical_offdiag_min": _json_float(np.min(q)),
        "pseudo_offdiag_max": _json_float(np.max(p)),
        "physical_offdiag_max": _json_float(np.max(q)),
        "pseudo_effective_rank": effective_rank(eig_p),
        "physical_effective_rank": effective_rank(eig_q),
        "pseudo_top5_eigenvalue_fraction": [_json_float(v) for v in (eig_p[::-1][:5] / np.sum(eig_p))],
        "physical_top5_eigenvalue_fraction": [_json_float(v) for v in (eig_q[::-1][:5] / np.sum(eig_q))],
    }


def linear_analysis_increment(h, innovation, r, b):
    h = np.asarray(h, dtype=float)
    innovation = np.asarray(innovation, dtype=float).reshape(-1)
    r = np.asarray(r, dtype=float)
    b = np.asarray(b, dtype=float)
    hb = h @ b
    s = hb @ h.T + r
    weights = np.linalg.solve(s, innovation)
    return b @ h.T @ weights


def compute_b_direction_metrics(truth_increment, posterior_increment, b_update):
    return {
        "posterior_vs_truth_cosine": cosine(posterior_increment, truth_increment),
        "b_update_vs_truth_cosine": cosine(b_update, truth_increment),
        "posterior_vs_b_update_cosine": cosine(posterior_increment, b_update),
        "posterior_vs_truth_sign_match_fraction": sign_match_fraction(posterior_increment, truth_increment),
        "b_update_vs_truth_sign_match_fraction": sign_match_fraction(b_update, truth_increment),
        "posterior_vs_b_update_sign_match_fraction": sign_match_fraction(posterior_increment, b_update),
        "truth_norm": _json_float(np.linalg.norm(truth_increment)),
        "posterior_increment_norm": _json_float(np.linalg.norm(posterior_increment)),
        "b_update_norm": _json_float(np.linalg.norm(b_update)),
    }


def physical_region_centroids(config):
    grid_path = Path(config["grid_file"])
    if not grid_path.is_absolute():
        grid_path = Path(config["input_dir"]) / "grid" / grid_path
    with xr.open_dataset(grid_path) as grid:
        lat2, lon2 = np.meshgrid(grid["lat"].values, grid["lon"].values, indexing="ij")
        regidx = np.asarray(grid["regidx"].values)
        land = np.asarray(grid["land"].values) == 1 if "land" in grid else np.isfinite(regidx)
        centroids = []
        for region_id in sorted(config["region_map"]):
            members = np.asarray(config["region_map"][region_id], dtype=int)
            mask = np.isin(regidx, members) & land
            if not np.any(mask):
                raise ValueError(f"No grid cells found for region {region_id}: {members.tolist()}")
            centroids.append([float(np.nanmean(lat2[mask])), float(np.nanmean(lon2[mask]))])
    return np.asarray(centroids, dtype=float)


def _temporal_correlation(time_coords, corr_len_hours):
    if corr_len_hours is None or corr_len_hours <= 0:
        return np.eye(len(time_coords))
    hours = np.array([t.astype("datetime64[h]").astype(int) for t in time_coords], dtype=float)
    dt = np.abs(hours[:, None] - hours[None, :])
    return np.exp(-(dt / float(corr_len_hours)))


def build_physical_hybrid_b(x_prior, physical_coords, config):
    alpha = config.get("hybrid_alpha", 0.5)
    c_t = _temporal_correlation(
        np.asarray(x_prior.time_coords),
        config.get("B_temporal_corr_len", config.get("temporal_corr_len", None)),
    )
    c_s = spatial_correlation_matrix(
        physical_coords,
        config.get("B_spatial_corr_len", config.get("spatial_corr_len", None)),
    )
    corr = np.kron(c_t, c_s)
    np.fill_diagonal(corr, 1.0)
    b_static = corr * config.get("B_scale_static", 3.0e-10)
    b_flow = corr * config.get("B_scale_flow", 1.5e-10)
    return alpha * b_static + (1.0 - alpha) * b_flow


def run_cycle_diagnostic(config_path, result_dir, cycle_idx):
    from fourdenvar.cycling_fourdenvar import (
        build_background_error_covariance,
        build_observation_error_covariance,
        compute_cycle_hours,
        get_n_time_steps,
    )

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

    innovation = y_obs - y_prior
    r = build_observation_error_covariance(len(innovation), config)
    b_static, b_flow = build_background_error_covariance(x_prior, config)
    alpha = config.get("hybrid_alpha", 0.5)
    b_pseudo = alpha * b_static + (1.0 - alpha) * b_flow
    physical_coords = physical_region_centroids(config)
    pseudo_coords = np.asarray(x_prior.grid_coords, dtype=float)
    b_physical = build_physical_hybrid_b(x_prior, physical_coords, config)

    delta_truth = np.asarray(x_truth.flux - x_prior.flux, dtype=float).reshape(-1)
    delta_post = np.asarray(x_post.transpose("time", "grid").values - x_prior.flux, dtype=float).reshape(-1)
    pseudo_update = linear_analysis_increment(h_cycle, innovation, r, b_pseudo)
    physical_update = linear_analysis_increment(h_cycle, innovation, r, b_physical)

    metrics = {
        "cycle": f"cycle_{cycle_idx:03d}",
        "spatial_b_comparison": compare_spatial_correlation_matrices(
            pseudo_coords,
            physical_coords,
            config.get("B_spatial_corr_len", config.get("spatial_corr_len", None)),
        ),
        "pseudo_b_update": compute_b_direction_metrics(delta_truth, delta_post, pseudo_update),
        "physical_b_update": compute_b_direction_metrics(delta_truth, delta_post, physical_update),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--cycle", type=int, default=1)
    parser.add_argument("--output-json")
    args = parser.parse_args()

    payload = run_cycle_diagnostic(args.config, args.result_dir, args.cycle)
    output = Path(args.output_json) if args.output_json else Path(args.result_dir) / "results" / f"b_structure_cycle_{args.cycle:03d}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
