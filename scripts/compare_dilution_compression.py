#!/usr/bin/env python

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def summarize_difference(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError(
            f"left and right must have matching shapes, got {left.shape} and {right.shape}"
        )
    diff = left - right
    abs_diff = np.abs(diff)
    return {
        "n_values": int(diff.size),
        "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "mean_abs_diff": float(np.mean(abs_diff)) if diff.size else 0.0,
        "max_abs_diff": float(np.max(abs_diff)) if diff.size else 0.0,
    }


def compare_hx_arrays(hx_raw, hx_cmp):
    hx_raw = np.asarray(hx_raw, dtype=float)
    hx_cmp = np.asarray(hx_cmp, dtype=float)
    summary = summarize_difference(hx_raw, hx_cmp)
    diff = hx_raw - hx_cmp
    summary["bias"] = float(np.mean(diff)) if diff.size else 0.0
    if diff.size >= 2:
        raw_std = float(np.std(hx_raw))
        cmp_std = float(np.std(hx_cmp))
        if raw_std == 0.0 or cmp_std == 0.0:
            summary["correlation"] = 1.0 if np.array_equal(hx_raw, hx_cmp) else 0.0
        else:
            summary["correlation"] = float(np.corrcoef(hx_raw, hx_cmp)[0, 1])
    else:
        summary["correlation"] = 1.0
    return summary


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping, got {type(config).__name__}")
    return config


def prepare_config(config):
    from fourdenvar.cycling_fourdenvar import sync_window_length_with_jacobian
    from utils.regional_aggregation import get_regional_aggregation_config

    config = copy.deepcopy(config)
    sync_window_length_with_jacobian(config)
    if config.get("use_regional_aggregation", False):
        n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        config["n_regions"] = n_regions
        config["region_map"] = region_map
        config["region_areas"] = region_areas
    return config


def resolve_cycle_hours(config, cycle_idx, n_time_steps):
    window_length = int(config.get("window_length", 6))
    cycle_interval = int(config.get("cycle_interval", 2))
    start_step = (cycle_idx - 1) * cycle_interval + 1
    end_step = min(start_step + window_length - 1, int(n_time_steps))
    return list(range(start_step, end_step + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    parser.parse_args()


if __name__ == "__main__":
    main()
