"""Rank HXW/YC active regions and generate smaller state-space configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_redesigned_osse_sign_convention import (  # noqa: E402
    build_cycle_operator,
    build_truth_state,
    ensure_regional_config,
    load_config,
)


def rank_regions(sensitivity, truth_gap):
    sensitivity = np.asarray(sensitivity, dtype=float).reshape(-1)
    truth_gap = np.asarray(truth_gap, dtype=float).reshape(-1)
    if sensitivity.shape != truth_gap.shape:
        raise ValueError(f"shape mismatch: {sensitivity.shape} vs {truth_gap.shape}")
    combined = sensitivity * truth_gap
    ranking = []
    for region in range(len(sensitivity)):
        ranking.append(
            {
                "region": int(region),
                "sensitivity_norm": float(sensitivity[region]),
                "truth_gap_norm": float(truth_gap[region]),
                "combined_score": float(combined[region]),
            }
        )
    return sorted(ranking, key=lambda item: (-item["combined_score"], item["region"]))


def build_active_region_map(selected_native_regions, source_grid_file):
    native_regions = sorted(int(region) for region in selected_native_regions)
    return {
        "n_regions": len(native_regions),
        "index_space": "native_region",
        "source_grid_file": source_grid_file,
        "native_regions": native_regions,
        "region_map": {str(i): [native_region] for i, native_region in enumerate(native_regions)},
    }


def state_regions_to_native_regions(selected_state_regions, region_map):
    native_regions = []
    for state_region in selected_state_regions:
        members = region_map[int(state_region)]
        native_regions.extend(int(member) for member in np.asarray(members, dtype=int).reshape(-1))
    return sorted(set(native_regions))


def update_config_for_active_regions(config, tag, n_regions, region_map_file):
    updated = dict(config)
    updated["name"] = f"{config['name']}_{tag}"
    updated["n_regions"] = int(n_regions)
    updated["region_map_file"] = region_map_file
    updated["subtract_inactive_background"] = True
    return updated


def compute_region_information(config_path, max_cycles=None):
    from fourdenvar.cycling_fourdenvar import compute_cycle_hours, get_n_time_steps

    config = ensure_regional_config(load_config(config_path))
    n_regions = int(config["n_regions"])
    sensitivity_sq = np.zeros(n_regions, dtype=float)
    truth_gap_sq = np.zeros(n_regions, dtype=float)
    n_time_steps = get_n_time_steps(config)
    cycle_dirs = range(1, 1 + int(np.ceil(n_time_steps / config.get("cycle_interval", 6))))
    if max_cycles is not None:
        cycle_dirs = list(cycle_dirs)[: int(max_cycles)]

    for cycle_idx in cycle_dirs:
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        if not cycle_hours:
            continue
        h_cycle, x_prior = build_cycle_operator(config, cycle_idx)
        x_truth = build_truth_state(config, cycle_hours)
        n_time_bins = x_prior.flux.shape[0]
        h_3d = np.asarray(h_cycle, dtype=float).reshape(h_cycle.shape[0], n_time_bins, n_regions)
        sensitivity_sq += np.sum(h_3d**2, axis=(0, 1))
        truth_gap_sq += np.sum((np.asarray(x_truth.flux) - np.asarray(x_prior.flux)) ** 2, axis=0)

    ranking = rank_regions(np.sqrt(sensitivity_sq), np.sqrt(truth_gap_sq))
    return {
        "ranking": ranking,
        "n_regions": n_regions,
        "max_cycles": max_cycles,
    }


def write_active_outputs(config_path, output_sizes, output_dir, max_cycles=None):
    config_path = Path(config_path)
    base_config = load_config(config_path)
    info = compute_region_information(config_path, max_cycles=max_cycles)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow_dir = Path(str(base_config.get("workflow_dir", REPO_ROOT))).resolve()
    grid_dir = workflow_dir / "input_dir" / "grid"
    config_dir = workflow_dir / "config" / "experiments"
    grid_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "active_region_ranking.json"
    summary_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    created = {"ranking": str(summary_path), "configs": [], "region_maps": []}
    ordered_regions = [item["region"] for item in info["ranking"]]
    for size in output_sizes:
        selected_state_regions = ordered_regions[: int(size)]
        selected = state_regions_to_native_regions(selected_state_regions, ensure_regional_config(dict(base_config))["region_map"])
        tag = f"active{int(size):02d}"
        region_map_name = f"region_map_grid3_prior_coverage_{tag}_byinfo.json"
        region_map_path = grid_dir / region_map_name
        payload = build_active_region_map(selected, source_grid_file=str(base_config.get("grid_file", "")))
        region_map_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        region_map_file = f"input_dir/grid/{region_map_name}"
        config_out = update_config_for_active_regions(base_config, tag, int(size), region_map_file)
        config_path_out = config_dir / (
            f"config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_physB_s050_bscale_x200_{tag}_b4_priorcov_redesigned_osse.yml"
        )
        config_path_out.write_text(yaml.safe_dump(config_out, sort_keys=False, allow_unicode=False), encoding="utf-8")
        created["region_maps"].append(str(region_map_path))
        created["configs"].append(str(config_path_out))
    return created


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[15, 20, 25])
    parser.add_argument("--output-dir", default="results/active_region_ranking")
    parser.add_argument("--max-cycles", type=int)
    args = parser.parse_args()
    created = write_active_outputs(args.config, args.sizes, args.output_dir, max_cycles=args.max_cycles)
    print(json.dumps(created, indent=2))


if __name__ == "__main__":
    main()
