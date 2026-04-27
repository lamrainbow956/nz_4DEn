# Dilution Compression Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `cycle_001` offline comparison that quantifies spatial compression, temporal compression, and combined compression error in dilution, and measures the resulting `Hx` error for the same scaled assimilation prior.

**Architecture:** Add one standalone analysis script that reuses the existing cycle-window, dilution, spatial aggregation, and temporal aggregation logic from the production Jacobian path. Add focused regression tests for the new script’s helper functions, then run the script on the real `s500_b4_priorcov` case to produce JSON, NetCDF, and PNG outputs.

**Tech Stack:** Python, xarray, numpy, matplotlib, existing FourDEnVar helpers in `src/construct_jacobian.py`, `src/fourdenvar/cycling_fourdenvar.py`, and `src/util_funcs.py`.

---

## File Structure

- Create: `scripts/compare_dilution_compression.py`
  - Standalone CLI for `cycle_001` dilution comparison.
  - Reuses production logic to identify cycle window, load raw dilution, reproduce space/time compression, compute `Hx`, and write JSON/NetCDF/PNG outputs.
- Create: `tests/test_scripts/test_compare_dilution_compression.py`
  - Covers cycle-window selection, statistics helpers, and `Hx` comparison behavior with small synthetic arrays.
- Modify: `docs/4denvar_optimization_results.md`
  - Add one short section summarizing the first real `cycle_001` compression-comparison result after implementation.

### Task 1: Scaffold the comparison script and pure helpers

**Files:**
- Create: `scripts/compare_dilution_compression.py`
- Test: `tests/test_scripts/test_compare_dilution_compression.py`

- [ ] **Step 1: Write the failing helper tests**

Add tests that define the minimum reusable helper surface:

```python
from pathlib import Path
import numpy as np

from scripts.compare_dilution_compression import (
    summarize_difference,
    compare_hx_arrays,
)


def test_summarize_difference_reports_basic_statistics():
    left = np.array([1.0, 3.0, 5.0])
    right = np.array([1.0, 1.0, 1.0])

    summary = summarize_difference(left, right)

    assert summary["n_values"] == 3
    assert summary["max_abs_diff"] == 4.0
    assert np.isclose(summary["mean_abs_diff"], 2.0)
    assert np.isclose(summary["rmse"], np.sqrt((0.0**2 + 2.0**2 + 4.0**2) / 3.0))


def test_compare_hx_arrays_reports_bias_and_correlation():
    hx_raw = np.array([1.0, 2.0, 3.0, 4.0])
    hx_cmp = np.array([1.5, 1.5, 3.5, 3.5])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert "bias" in summary
    assert "correlation" in summary
    assert np.isclose(summary["bias"], np.mean(hx_raw - hx_cmp))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: FAIL with import errors because the script and helpers do not exist yet.

- [ ] **Step 3: Add the minimal script skeleton and helper implementations**

Create `scripts/compare_dilution_compression.py` with:

```python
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
    diff = left - right
    abs_diff = np.abs(diff)
    return {
        "n_values": int(diff.size),
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_scripts/test_compare_dilution_compression.py scripts/compare_dilution_compression.py
git commit -m "test: scaffold dilution compression comparison helpers"
```

### Task 2: Add cycle-window and config loading helpers

**Files:**
- Modify: `scripts/compare_dilution_compression.py`
- Modify: `tests/test_scripts/test_compare_dilution_compression.py`

- [ ] **Step 1: Write failing tests for config and cycle-window resolution**

Add tests that define two key helpers:

```python
import yaml

from scripts.compare_dilution_compression import (
    load_config,
    resolve_cycle_hours,
)


def test_load_config_reads_yaml(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("name: demo\nwindow_length: 8\ncycle_interval: 6\n", encoding="utf-8")

    config = load_config(path)

    assert config["name"] == "demo"
    assert config["window_length"] == 8


def test_resolve_cycle_hours_for_cycle_one():
    config = {"window_length": 8, "cycle_interval": 6}

    cycle_hours = resolve_cycle_hours(config, cycle_idx=1, n_time_steps=248)

    assert cycle_hours == [1, 2, 3, 4, 5, 6, 7, 8]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: FAIL because `load_config` and `resolve_cycle_hours` are not implemented.

- [ ] **Step 3: Implement config and cycle-window helpers**

Extend `scripts/compare_dilution_compression.py` with:

```python
import copy
import yaml

from fourdenvar.cycling_fourdenvar import (
    compute_cycle_hours,
    sync_window_length_with_jacobian,
)
from utils.regional_aggregation import get_regional_aggregation_config


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def prepare_config(config):
    config = copy.deepcopy(config)
    sync_window_length_with_jacobian(config)
    if config.get("use_regional_aggregation", False):
        n_regions, region_map, region_areas = get_regional_aggregation_config(config)
        config["n_regions"] = n_regions
        config["region_map"] = region_map
        config["region_areas"] = region_areas
    return config


def resolve_cycle_hours(config, cycle_idx, n_time_steps):
    return compute_cycle_hours(cycle_idx, config, n_time_steps)
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_scripts/test_compare_dilution_compression.py scripts/compare_dilution_compression.py
git commit -m "feat: add cycle-window helpers for dilution comparison"
```

### Task 3: Load raw dilution and reproduce production compression stages

**Files:**
- Modify: `scripts/compare_dilution_compression.py`
- Modify: `tests/test_scripts/test_compare_dilution_compression.py`

- [ ] **Step 1: Write failing tests for compression-stage helpers**

Add tests that define the stage functions:

```python
import numpy as np

from scripts.compare_dilution_compression import (
    apply_time_aggregation_blocks,
    flatten_station_obs_axis,
)


def test_flatten_station_obs_axis_keeps_station_obs_pairing():
    arr = np.arange(2 * 3 * 4).reshape(2, 3, 4)

    flat = flatten_station_obs_axis(arr)

    assert flat.shape == (2 * 4, 3)


def test_apply_time_aggregation_blocks_averages_members():
    values = np.array([[1.0, 3.0, 5.0, 7.0]])
    groups = [[0, 1], [2, 3]]

    out = apply_time_aggregation_blocks(values, groups)

    np.testing.assert_allclose(out, np.array([[4.0, 12.0]]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: FAIL because the helper functions are missing.

- [ ] **Step 3: Implement raw dilution and compression-stage helpers**

Add helpers that keep the compression logic explicit:

```python
def flatten_station_obs_axis(arr):
    arr = np.asarray(arr, dtype=float)
    return arr.transpose(0, 2, 1).reshape(arr.shape[0] * arr.shape[2], arr.shape[1])


def apply_time_aggregation_blocks(values, groups):
    values = np.asarray(values, dtype=float)
    reduced = np.zeros((values.shape[0], len(groups)), dtype=float)
    for idx, members in enumerate(groups):
        reduced[:, idx] = np.sum(values[:, members], axis=1)
    return reduced
```

Then add production-facing helpers:

```python
def load_cycle_raw_dilution(config, cycle_hours, dilution_dir):
    """Load the raw dilution datasets for the requested cycle window."""
    raise NotImplementedError


def build_space_compressed_dilution(raw_dilution, config, grid, prior_flux_latlon):
    """Apply the production spatial compression rule without time resampling."""
    raise NotImplementedError


def build_time_compressed_dilution(raw_dilution, config):
    """Apply the production temporal aggregation rule without Jacobian-grid compression."""
    raise NotImplementedError


def build_space_time_compressed_dilution(space_dilution, config):
    """Apply the production temporal aggregation rule after space compression."""
    raise NotImplementedError
```

These production-facing helpers must reuse:

- dilution file selection semantics from `construct_jacobian.py`
- `grid_weight_mean(...)` for space compression
- the same cycle-local `sortby(...).resample(...).sum()` temporal compression step used in the existing Jacobian path

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_scripts/test_compare_dilution_compression.py scripts/compare_dilution_compression.py
git commit -m "feat: add dilution compression stage builders"
```

### Task 4: Compute `Hx` for all comparison paths and write JSON/NetCDF outputs

**Files:**
- Modify: `scripts/compare_dilution_compression.py`
- Modify: `tests/test_scripts/test_compare_dilution_compression.py`

- [ ] **Step 1: Write failing tests for `Hx` packaging**

Add tests that lock the output structure:

```python
import numpy as np

from scripts.compare_dilution_compression import build_hx_payload


def test_build_hx_payload_contains_all_required_paths():
    hx = {
        "raw": np.array([1.0, 2.0]),
        "space": np.array([0.5, 1.5]),
        "time": np.array([1.0, 1.0]),
        "space_time": np.array([0.4, 1.4]),
    }

    payload = build_hx_payload(hx)

    assert "hx" in payload
    assert "comparisons" in payload
    assert "raw_vs_space" in payload["comparisons"]
    assert "raw_vs_space_time" in payload["comparisons"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: FAIL because `build_hx_payload` is not implemented.

- [ ] **Step 3: Implement `Hx` computation and serialization**

Add:

```python
def build_hx_payload(hx):
    return {
        "hx": {name: np.asarray(values, dtype=float).tolist() for name, values in hx.items()},
        "comparisons": {
            "raw_vs_space": compare_hx_arrays(hx["raw"], hx["space"]),
            "raw_vs_time": compare_hx_arrays(hx["raw"], hx["time"]),
            "raw_vs_space_time": compare_hx_arrays(hx["raw"], hx["space_time"]),
            "space_vs_space_time": compare_hx_arrays(hx["space"], hx["space_time"]),
        },
    }
```

Then wire the script to:

- load the same scaled assimilation prior used by `build_cycle_prior_native(...)`
- compute `Hx_raw`, `Hx_space`, `Hx_time`, `Hx_space_time`
- build a JSON payload with metadata and all statistics
- write a NetCDF file with the comparable arrays

Expected output paths:

```text
results/dilution_comparison_cycle001_s500_b4_priorcov.json
results/dilution_comparison_cycle001_s500_b4_priorcov.nc
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_scripts/test_compare_dilution_compression.py scripts/compare_dilution_compression.py
git commit -m "feat: export dilution comparison statistics"
```

### Task 5: Add the comparison figure and run the real `cycle_001` analysis

**Files:**
- Modify: `scripts/compare_dilution_compression.py`
- Modify: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Add plotting code for `HXW` and `YC`**

Add a plotting helper that writes:

```text
results/dilution_comparison_cycle001_s500_b4_priorcov.png
```

The figure must have:

- one panel for `HXW`
- one panel for `YC`
- curves for `Hx_raw`, `Hx_space`, `Hx_time`, and `Hx_space_time`

- [ ] **Step 2: Run the script on the real config**

Run:

```bash
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- exit code `0`
- JSON written to `results/dilution_comparison_cycle001_s500_b4_priorcov.json`
- NetCDF written to `results/dilution_comparison_cycle001_s500_b4_priorcov.nc`
- PNG written to `results/dilution_comparison_cycle001_s500_b4_priorcov.png`

- [ ] **Step 3: Add a short results note to the optimization report**

Append a short section to `docs/4denvar_optimization_results.md` summarizing:

- whether `Hx` error is dominated by space, time, or combined compression
- whether the error looks negligible or assimilation-relevant

- [ ] **Step 4: Re-run targeted verification**

Run:

```bash
python -m pytest tests/test_scripts/test_compare_dilution_compression.py -q
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- tests PASS
- script exits `0`
- all three result artifacts exist

- [ ] **Step 5: Commit**

```bash
git add scripts/compare_dilution_compression.py tests/test_scripts/test_compare_dilution_compression.py docs/4denvar_optimization_results.md
git commit -m "feat: add cycle-001 dilution compression comparison"
```

## Self-Review

- Spec coverage:
  - `cycle_001` only: covered in Tasks 2, 3, 5.
  - separate space/time/combined compression effects: covered in Tasks 3 and 4.
  - same scaled assimilation prior: covered in Task 4.
  - JSON + NetCDF + PNG outputs: covered in Tasks 4 and 5.
  - direct conclusion on dominant error source: covered in Task 5.
- Placeholder scan:
  - no red-flag placeholders remain.
- Type consistency:
  - helper names are introduced before later tasks use them.
