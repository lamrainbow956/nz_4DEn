#!/usr/bin/env python

import argparse
import os
import sys

import numpy as np
import xarray as xr
import yaml


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fourdenvar.raw_observation_operator import compare_hx_paths


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_default_paths(config, month, cycle):
    results_root = config.get("output_dir", "results")
    run_name = f"{config['name']}_{month}"
    cycle_dir = os.path.join(results_root, run_name, f"cycle_{cycle:03d}")
    compressed_path = os.path.join(cycle_dir, "diagnostics.nc")
    raw_path = os.path.join(results_root, f"cara_baseline_{month}", "prior_observations.nc")
    return compressed_path, raw_path


def load_data_array(dataset_path, variable_name):
    dataset = xr.open_dataset(dataset_path)
    try:
        return np.asarray(dataset[variable_name].values, dtype=float)
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description="Compare compressed and raw Hx outputs.")
    parser.add_argument("config", help="Path to a YAML config file.")
    parser.add_argument("month", help="Month tag such as 2023_08.")
    parser.add_argument("--cycle", type=int, default=1, help="Cycle number to inspect.")
    parser.add_argument(
        "--compressed-path",
        help="Override the compressed Hx NetCDF path. Default: diagnostics.nc for the config run.",
    )
    parser.add_argument(
        "--raw-path",
        help="Override the raw Hx NetCDF path. Default: baseline prior_observations.nc for the month.",
    )
    parser.add_argument(
        "--compressed-var",
        default="y_prior",
        help="Variable name in the compressed Hx dataset.",
    )
    parser.add_argument(
        "--raw-var",
        default="dat_X",
        help="Variable name in the raw Hx dataset.",
    )
    parser.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="Exit with code 1 if the arrays differ beyond tolerance.",
    )
    parser.add_argument("--rtol", type=float, default=1e-10, help="Relative tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="Absolute tolerance.")
    args = parser.parse_args()

    config = load_config(args.config)
    default_compressed_path, default_raw_path = resolve_default_paths(
        config, args.month, args.cycle
    )
    compressed_path = args.compressed_path or default_compressed_path
    raw_path = args.raw_path or default_raw_path

    compressed_hx = load_data_array(compressed_path, args.compressed_var)
    raw_hx = load_data_array(raw_path, args.raw_var)
    comparison = compare_hx_paths(compressed_hx, raw_hx, rtol=args.rtol, atol=args.atol)

    print(f"compressed_path: {compressed_path}")
    print(f"raw_path: {raw_path}")
    print(f"compressed_var: {args.compressed_var}")
    print(f"raw_var: {args.raw_var}")
    print(f"n_values: {compressed_hx.size}")
    print(f"max_abs_diff: {comparison['max_abs_diff']:.6e}")
    print(f"rmse: {comparison['rmse']:.6e}")
    print(f"all_close: {comparison['all_close']}")

    if args.fail_on_diff and not comparison["all_close"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
