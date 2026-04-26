#!/usr/bin/env python

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    parser.parse_args()


if __name__ == "__main__":
    main()
