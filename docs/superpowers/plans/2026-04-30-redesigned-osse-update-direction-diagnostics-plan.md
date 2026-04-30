# Redesigned OSSE Update Direction Diagnostics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build diagnostics that explain why redesigned OSSE posterior regional monthly increments point away from the truth increment.

**Architecture:** Add two offline scripts that reuse the current hourly-native FourDEnVar operator path without rerunning assimilation. The scripts write JSON and PNG products under `results/`, then a controlled `mean-state` experiment can be run only if the diagnostics indicate a state-semantics issue.

**Tech Stack:** Python, NumPy, xarray, Matplotlib, existing FourDEnVar helpers in `src/fourdenvar`, pytest.

---

## File Structure

- Create `scripts/diagnose_region_operator_sign.py`
  - Loads the redesigned OSSE config and result directory.
  - Reuses `hourly_native_response`, `build_region_shape_operator_for_cycle`, and observation aggregation helpers.
  - Writes region-level operator sign, truth increment sign, and posterior increment sign diagnostics.

- Create `tests/test_scripts/test_diagnose_region_operator_sign.py`
  - Unit tests schema and sign calculations using small synthetic arrays.

- Create `scripts/diagnose_truth_projection.py`
  - Projects truth flux into the configured regional state space.
  - Recomputes projected observations with the same `S/H/A` operator semantics.
  - Writes all/station/cycle projection metrics and a timeseries plot.

- Create `tests/test_scripts/test_diagnose_truth_projection.py`
  - Unit tests metric calculations and output schema using small synthetic arrays.

- Create `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml`
  - Controlled `mean-state` experiment config.

- Create `scripts/compare_redesigned_osse_meanstate.py`
  - Compares baseline redesigned OSSE against the mean-state experiment after it is run.

---

### Task 1: Operator Sign Diagnostic Script

**Files:**
- Create: `scripts/diagnose_region_operator_sign.py`
- Create: `tests/test_scripts/test_diagnose_region_operator_sign.py`

- [ ] **Step 1: Write failing tests for sign and schema helpers**

Create `tests/test_scripts/test_diagnose_region_operator_sign.py`:

```python
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from diagnose_region_operator_sign import (
    compute_sign_agreement,
    summarize_region_signs,
)


def test_compute_sign_agreement_handles_zero_values():
    assert compute_sign_agreement(1.0, 2.0) is True
    assert compute_sign_agreement(-1.0, 2.0) is False
    assert compute_sign_agreement(0.0, 2.0) is False
    assert compute_sign_agreement(1.0, 0.0) is False


def test_summarize_region_signs_returns_expected_schema():
    sensitivity = np.array(
        [
            [2.0, 1.0],
            [-3.0, -1.0],
        ],
        dtype=float,
    )
    truth_increment = np.array([0.5, -0.2], dtype=float)
    posterior_increment = np.array([-0.4, -0.1], dtype=float)

    summary = summarize_region_signs(
        sensitivity_by_region_station=sensitivity,
        truth_increment=truth_increment,
        posterior_increment=posterior_increment,
        station_names=["YC", "HXW"],
    )

    assert summary["n_regions"] == 2
    assert summary["station_names"] == ["YC", "HXW"]
    assert summary["regions"][0]["region_id"] == 0
    assert summary["regions"][0]["combined_sensitivity"] == 3.0
    assert summary["regions"][0]["operator_vs_truth_sign_match"] is True
    assert summary["regions"][0]["posterior_vs_truth_sign_match"] is False
    assert summary["regions"][1]["operator_vs_truth_sign_match"] is True
    assert "top_truth_increment_regions" in summary


def test_summary_is_json_serializable(tmp_path):
    summary = summarize_region_signs(
        sensitivity_by_region_station=np.array([[1.0]], dtype=float),
        truth_increment=np.array([1.0], dtype=float),
        posterior_increment=np.array([1.0], dtype=float),
        station_names=["YC"],
    )
    output = tmp_path / "summary.json"
    output.write_text(json.dumps(summary, indent=2))
    loaded = json.loads(output.read_text())
    assert loaded["regions"][0]["region_id"] == 0
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_diagnose_region_operator_sign.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'diagnose_region_operator_sign'`.

- [ ] **Step 3: Implement sign helpers and CLI skeleton**

Create `scripts/diagnose_region_operator_sign.py`:

```python
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from util_funcs import configure, read_configs
from fourdenvar.cycling_fourdenvar import (
    build_region_shape_operator_for_cycle,
    compute_cycle_hours,
    compute_n_cycles,
    extract_native_jacobian_for_cycle,
    get_jacobian_start_date,
    get_n_time_steps,
    get_native_jacobian_grid_count,
    sync_window_length_with_jacobian,
)
from fourdenvar.hourly_native_response import build_hourly_native_response_source_for_cycle
from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix
from utils.regional_aggregation import aggregate_flux_to_regions, get_regional_aggregation_config
from fourdenvar.cycling_fourdenvar import build_cycle_prior_native


def sign_value(value):
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def compute_sign_agreement(a, b):
    return sign_value(float(a)) != 0 and sign_value(float(a)) == sign_value(float(b))


def summarize_region_signs(
    sensitivity_by_region_station,
    truth_increment,
    posterior_increment,
    station_names,
):
    sensitivity = np.asarray(sensitivity_by_region_station, dtype=float)
    truth_increment = np.asarray(truth_increment, dtype=float)
    posterior_increment = np.asarray(posterior_increment, dtype=float)
    combined = np.sum(sensitivity, axis=1)
    norm = np.linalg.norm(sensitivity, axis=1)

    regions = []
    for region_id in range(sensitivity.shape[0]):
        regions.append(
            {
                "region_id": int(region_id),
                "station_sensitivity": {
                    str(station_names[idx]): float(sensitivity[region_id, idx])
                    for idx in range(len(station_names))
                },
                "combined_sensitivity": float(combined[region_id]),
                "sensitivity_norm": float(norm[region_id]),
                "truth_increment": float(truth_increment[region_id]),
                "posterior_increment": float(posterior_increment[region_id]),
                "operator_sign": sign_value(combined[region_id]),
                "truth_increment_sign": sign_value(truth_increment[region_id]),
                "posterior_increment_sign": sign_value(posterior_increment[region_id]),
                "operator_vs_truth_sign_match": compute_sign_agreement(
                    combined[region_id], truth_increment[region_id]
                ),
                "operator_vs_posterior_sign_match": compute_sign_agreement(
                    combined[region_id], posterior_increment[region_id]
                ),
                "posterior_vs_truth_sign_match": compute_sign_agreement(
                    posterior_increment[region_id], truth_increment[region_id]
                ),
            }
        )

    return {
        "n_regions": int(sensitivity.shape[0]),
        "station_names": [str(name) for name in station_names],
        "regions": regions,
        "top_truth_increment_regions": np.argsort(-np.abs(truth_increment))[:10].astype(int).tolist(),
        "top_sensitivity_regions": np.argsort(-norm)[:10].astype(int).tolist(),
    }


def _monthly_region_truth_prior(config):
    n_time_steps = get_n_time_steps(config)
    cycle_hours = compute_cycle_hours(1, config, n_time_steps)
    prior_native = build_cycle_prior_native(cycle_hours, config).flux.mean(axis=0)
    true_config = dict(config)
    true_config["prior_flux"] = config["true_flux_path"]
    true_config["flux_scale"] = 1.0
    true_native = build_cycle_prior_native(cycle_hours, true_config).flux.mean(axis=0)
    n_regions, region_map, _ = get_regional_aggregation_config(config)
    prior_region = aggregate_flux_to_regions(
        prior_native[None, :],
        region_map,
        n_regions,
        None,
        aggregation_method=config.get("flux_aggregation_method", "sum"),
    )[0]
    true_region = aggregate_flux_to_regions(
        true_native[None, :],
        region_map,
        n_regions,
        None,
        aggregation_method=config.get("flux_aggregation_method", "sum"),
    )[0]
    return prior_region, true_region


def _posterior_region_monthly(result_dir):
    post_path = Path(result_dir) / "post_flux_monthly_reg.nc"
    with xr.open_dataset(post_path) as ds:
        var = list(ds.data_vars)[0]
        return np.asarray(ds[var].values, dtype=float).reshape(-1)


def compute_region_sensitivity(config):
    config = sync_window_length_with_jacobian(config)
    n_time_steps = get_n_time_steps(config)
    n_cycles = compute_n_cycles(config, n_time_steps)
    jacobian_start_date = get_jacobian_start_date(config)
    n_native_grid = get_native_jacobian_grid_count(config)
    station_names = list(config.get("stations", ["YC", "HXW"]))
    n_regions = int(config["n_regions"])
    sensitivity = np.zeros((n_regions, len(station_names)), dtype=float)

    for cycle_idx in range(1, n_cycles + 1):
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        hourly_local_h = build_hourly_native_response_source_for_cycle(
            cycle_hours=cycle_hours,
            config=config,
            jacobian_start_date=jacobian_start_date,
            n_regions=n_native_grid,
        )
        h_full_hourly = np.zeros(
            (
                max(cycle_hours),
                hourly_local_h.shape[1],
                hourly_local_h.shape[2],
                hourly_local_h.shape[3],
            ),
            dtype=float,
        )
        for obs_idx, cycle_hour in enumerate(cycle_hours):
            h_full_hourly[cycle_hour - 1, :, :, :] = hourly_local_h[obs_idx]

        h_native = extract_native_jacobian_for_cycle(h_full_hourly, cycle_hours, config)
        shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
        h_region = h_native @ shape_operator
        n_state_bins = h_region.shape[1] // n_regions
        h_region = h_region.reshape(len(cycle_hours), len(station_names), n_state_bins, n_regions)
        sensitivity += np.nanmean(h_region, axis=(0, 2)).T

    return sensitivity / float(n_cycles), station_names


def plot_sign_summary(summary, output_path):
    regions = summary["regions"]
    ids = np.array([region["region_id"] for region in regions], dtype=int)
    truth = np.array([region["truth_increment"] for region in regions], dtype=float)
    post = np.array([region["posterior_increment"] for region in regions], dtype=float)
    operator = np.array([region["combined_sensitivity"] for region in regions], dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].bar(ids, truth)
    axes[0].set_ylabel("true-prior")
    axes[1].bar(ids, post)
    axes[1].set_ylabel("post-prior")
    axes[2].bar(ids, operator)
    axes[2].set_ylabel("operator")
    axes[2].set_xlabel("region")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output-json", default="results/redesigned_osse_region_operator_sign_diagnostics.json")
    parser.add_argument("--output-plot", default="results/redesigned_osse_region_operator_sign_vs_increment.png")
    args = parser.parse_args()

    config = configure(2023, 8, read_configs(args.config))
    sensitivity, station_names = compute_region_sensitivity(config)
    prior_region, true_region = _monthly_region_truth_prior(config)
    post_region = _posterior_region_monthly(args.result_dir)
    summary = summarize_region_signs(
        sensitivity_by_region_station=sensitivity,
        truth_increment=true_region - prior_region,
        posterior_increment=post_region - prior_region,
        station_names=station_names,
    )

    output_json = REPO_ROOT / args.output_json
    output_plot = REPO_ROOT / args.output_plot
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2))
    plot_sign_summary(summary, output_plot)
    print(f"Wrote {output_json}")
    print(f"Wrote {output_plot}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_scripts/test_diagnose_region_operator_sign.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Run diagnostic on redesigned OSSE baseline**

Run:

```powershell
python scripts/diagnose_region_operator_sign.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml --result-dir results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_redesigned_osse_2023_08
```

Expected:

- `results/redesigned_osse_region_operator_sign_diagnostics.json`
- `results/redesigned_osse_region_operator_sign_vs_increment.png`

- [ ] **Step 6: Commit Task 1**

Run:

```powershell
git add scripts/diagnose_region_operator_sign.py tests/test_scripts/test_diagnose_region_operator_sign.py
git commit -m "feat: add redesigned OSSE operator sign diagnostic"
```

---

### Task 2: Truth Projection Diagnostic Script

**Files:**
- Create: `scripts/diagnose_truth_projection.py`
- Create: `tests/test_scripts/test_diagnose_truth_projection.py`

- [ ] **Step 1: Write failing tests for metric helpers**

Create `tests/test_scripts/test_diagnose_truth_projection.py`:

```python
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from diagnose_truth_projection import compute_metrics, summarize_projection


def test_compute_metrics_reports_rmse_bias_and_corr():
    result = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 5.0]))
    assert result["n"] == 3
    assert np.isclose(result["rmse"], np.sqrt(5.0 / 3.0))
    assert np.isclose(result["bias"], -2.0 / 3.0)
    assert result["corr"] > 0.99


def test_summarize_projection_returns_station_metrics():
    full = np.array([[1.0, 2.0], [3.0, 4.0]])
    projected = np.array([[1.0, 1.0], [2.0, 4.0]])
    summary = summarize_projection(full, projected, station_names=["YC", "HXW"])

    assert summary["overall"]["n"] == 4
    assert set(summary["stations"].keys()) == {"YC", "HXW"}
    assert summary["stations"]["YC"]["n"] == 2


def test_projection_summary_is_json_serializable(tmp_path):
    summary = summarize_projection(
        np.array([[1.0]], dtype=float),
        np.array([[1.0]], dtype=float),
        station_names=["YC"],
    )
    path = tmp_path / "projection.json"
    path.write_text(json.dumps(summary, indent=2))
    assert json.loads(path.read_text())["overall"]["rmse"] == 0.0
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_diagnose_truth_projection.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'diagnose_truth_projection'`.

- [ ] **Step 3: Implement projection helpers and CLI**

Create `scripts/diagnose_truth_projection.py`:

```python
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from util_funcs import configure, read_configs
from fourdenvar.cycling_fourdenvar import (
    build_cycle_prior,
    build_region_shape_operator_for_cycle,
    compute_cycle_hours,
    compute_n_cycles,
    extract_native_jacobian_for_cycle,
    get_jacobian_start_date,
    get_n_time_steps,
    get_native_jacobian_grid_count,
    sync_window_length_with_jacobian,
)
from fourdenvar.hourly_native_response import build_hourly_native_response_source_for_cycle
from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix


def compute_metrics(predicted, truth):
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    truth = np.asarray(truth, dtype=float).reshape(-1)
    mask = np.isfinite(predicted) & np.isfinite(truth)
    predicted = predicted[mask]
    truth = truth[mask]
    if predicted.size == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "corr": float("nan")}
    difference = predicted - truth
    return {
        "n": int(predicted.size),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "mae": float(np.mean(np.abs(difference))),
        "bias": float(np.mean(difference)),
        "corr": float(np.corrcoef(predicted, truth)[0, 1]) if predicted.size > 1 else float("nan"),
    }


def summarize_projection(full_observations, projected_observations, station_names):
    full = np.asarray(full_observations, dtype=float)
    projected = np.asarray(projected_observations, dtype=float)
    if full.shape != projected.shape:
        raise ValueError(f"Observation arrays must match, got {full.shape} and {projected.shape}")
    return {
        "shape": [int(value) for value in full.shape],
        "overall": compute_metrics(projected, full),
        "stations": {
            str(station_names[idx]): compute_metrics(projected[idx], full[idx])
            for idx in range(full.shape[0])
        },
    }


def _load_synthetic_obs(config):
    obs_path = Path(config["input_dir"]) / "observations" / "synthetic" / f"synth_{config['biosynthType']}.nc"
    with xr.open_dataset(obs_path) as ds:
        return ds.load()


def _project_truth_for_cycle(config, cycle_hours, hourly_local_h):
    truth_config = dict(config)
    truth_config["prior_flux"] = config["true_flux_path"]
    truth_config["flux_scale"] = 1.0
    truth_state = build_cycle_prior(cycle_hours, truth_config)
    shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)

    h_full_hourly = np.zeros(
        (
            max(cycle_hours),
            hourly_local_h.shape[1],
            hourly_local_h.shape[2],
            hourly_local_h.shape[3],
        ),
        dtype=float,
    )
    for obs_idx, cycle_hour in enumerate(cycle_hours):
        h_full_hourly[cycle_hour - 1, :, :, :] = hourly_local_h[obs_idx]
    h_native = extract_native_jacobian_for_cycle(h_full_hourly, cycle_hours, config)

    n_station = h_native.shape[0] // len(cycle_hours)
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=cycle_hours,
        sub_daily_agg=config.get("sub_daily_agg", config.get("obs_agg", "3h")),
        n_stations=n_station,
        reduction="sum",
    )
    hourly_hx = h_native @ shape_operator @ truth_state.to_flat()
    return aggregation @ hourly_hx


def compute_projection(config):
    config = sync_window_length_with_jacobian(config)
    synthetic = _load_synthetic_obs(config)
    station_names = [str(value) for value in synthetic["station"].values]
    obs_values = np.asarray(synthetic["dat_X"].values, dtype=float)
    obs_times = np.asarray(synthetic["obs_time"].values, dtype="datetime64[ns]")

    n_time_steps = get_n_time_steps(config)
    n_cycles = compute_n_cycles(config, n_time_steps)
    jacobian_start_date = get_jacobian_start_date(config)
    n_native_grid = get_native_jacobian_grid_count(config)

    projected_by_time = {}
    full_by_time = {}

    for cycle_idx in range(1, n_cycles + 1):
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        hourly_local_h = build_hourly_native_response_source_for_cycle(
            cycle_hours=cycle_hours,
            config=config,
            jacobian_start_date=jacobian_start_date,
            n_regions=n_native_grid,
        )
        projected = _project_truth_for_cycle(config, cycle_hours, hourly_local_h)
        n_station = len(station_names)
        step_hours = int(str(config.get("sub_daily_agg", "3h")).lower().replace("h", ""))
        bucket_ids = sorted({(int(hour) - 1) // step_hours for hour in cycle_hours})
        projected_2d = projected.reshape(len(bucket_ids), n_station)
        for row_idx, bucket_id in enumerate(bucket_ids):
            end_idx = min((bucket_id + 1) * step_hours - 1, len(obs_times) - 1)
            timestamp = obs_times[end_idx]
            full_column = obs_values[:, end_idx]
            projected_by_time.setdefault(timestamp, []).append(projected_2d[row_idx])
            full_by_time.setdefault(timestamp, []).append(full_column)

    stitched_times = sorted(projected_by_time.keys())
    projected_matrix = np.stack(
        [np.mean(np.stack(projected_by_time[t], axis=0), axis=0) for t in stitched_times],
        axis=1,
    )
    full_matrix = np.stack(
        [np.mean(np.stack(full_by_time[t], axis=0), axis=0) for t in stitched_times],
        axis=1,
    )
    return full_matrix, projected_matrix, station_names, np.array(stitched_times, dtype="datetime64[ns]")


def plot_projection(full, projected, station_names, obs_times, output_path):
    fig, axes = plt.subplots(len(station_names), 1, figsize=(12, 3.5 * len(station_names)), sharex=True)
    if len(station_names) == 1:
        axes = [axes]
    for idx, station in enumerate(station_names):
        axes[idx].plot(obs_times, full[idx], label="full truth", linewidth=1.5)
        axes[idx].plot(obs_times, projected[idx], label="projected truth", linewidth=1.2)
        axes[idx].set_ylabel(str(station))
        axes[idx].legend(loc="best")
    axes[-1].set_xlabel("time")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-json", default="results/redesigned_osse_truth_projection_diagnostics.json")
    parser.add_argument("--output-plot", default="results/redesigned_osse_truth_projection_timeseries.png")
    args = parser.parse_args()

    config = configure(2023, 8, read_configs(args.config))
    full, projected, station_names, obs_times = compute_projection(config)
    summary = summarize_projection(full, projected, station_names)

    output_json = REPO_ROOT / args.output_json
    output_plot = REPO_ROOT / args.output_plot
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2))
    plot_projection(full, projected, station_names, obs_times, output_plot)
    print(f"Wrote {output_json}")
    print(f"Wrote {output_plot}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_scripts/test_diagnose_truth_projection.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Run projection diagnostic on redesigned OSSE baseline**

Run:

```powershell
python scripts/diagnose_truth_projection.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml
```

Expected:

- `results/redesigned_osse_truth_projection_diagnostics.json`
- `results/redesigned_osse_truth_projection_timeseries.png`

- [ ] **Step 6: Commit Task 2**

Run:

```powershell
git add scripts/diagnose_truth_projection.py tests/test_scripts/test_diagnose_truth_projection.py
git commit -m "feat: add redesigned OSSE truth projection diagnostic"
```

---

### Task 3: Mean-State Controlled Experiment

**Files:**
- Create: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml`
- Create: `scripts/compare_redesigned_osse_meanstate.py`

- [ ] **Step 1: Create mean-state config**

Create `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml` by copying the current redesigned OSSE baseline and changing only these fields:

```yaml
name: cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_redesigned_osse_meanstate
flux_aggregation_method: mean
flux_redistribution_method: mean
```

All other fields must match:

`config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml`

- [ ] **Step 2: Run mean-state experiment only after Tasks 1 and 2 are reviewed**

Run:

```powershell
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml
```

Expected:

- result directory `results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_redesigned_osse_meanstate_2023_08`
- `combined.nc`
- `post_flux_combined.nc`
- `true/prior/post_observations.nc`
- monthly flux plots

- [ ] **Step 3: Implement comparison script**

Create `scripts/compare_redesigned_osse_meanstate.py`:

```python
import json
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]


def metrics(predicted, truth):
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    truth = np.asarray(truth, dtype=float).reshape(-1)
    mask = np.isfinite(predicted) & np.isfinite(truth)
    predicted = predicted[mask]
    truth = truth[mask]
    diff = predicted - truth
    return {
        "n": int(predicted.size),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "corr": float(np.corrcoef(predicted, truth)[0, 1]) if predicted.size > 1 else float("nan"),
    }


def load_var(result_dir, filename):
    with xr.open_dataset(Path(result_dir) / filename) as ds:
        var = list(ds.data_vars)[0]
        return np.asarray(ds[var].values, dtype=float)


def summarize_case(result_dir):
    result_dir = Path(result_dir)
    true_flux = load_var(result_dir, "true_flux_monthly_lat_lon.nc")
    prior_flux = load_var(result_dir, "prior_flux_monthly_lat_lon.nc")
    post_flux = load_var(result_dir, "post_flux_monthly_lat_lon.nc")
    true_obs = load_var(result_dir, "true_observations.nc")
    prior_obs = load_var(result_dir, "prior_observations.nc")
    post_obs = load_var(result_dir, "post_observations.nc")
    return {
        "monthly_flux": {
            "prior_vs_true": metrics(prior_flux, true_flux),
            "post_vs_true": metrics(post_flux, true_flux),
            "prior_mean_abs": float(np.nanmean(np.abs(prior_flux))),
            "post_mean_abs": float(np.nanmean(np.abs(post_flux))),
            "true_mean_abs": float(np.nanmean(np.abs(true_flux))),
        },
        "observations": {
            "prior_vs_true": metrics(prior_obs, true_obs),
            "post_vs_true": metrics(post_obs, true_obs),
        },
    }


def main():
    baseline = REPO_ROOT / "results" / "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_redesigned_osse_2023_08"
    meanstate = REPO_ROOT / "results" / "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_redesigned_osse_meanstate_2023_08"
    summary = {
        "baseline": summarize_case(baseline),
        "meanstate": summarize_case(meanstate),
    }
    output = REPO_ROOT / "results" / "redesigned_osse_meanstate_comparison.json"
    output.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run comparison script after mean-state experiment**

Run:

```powershell
python scripts/compare_redesigned_osse_meanstate.py
```

Expected:

- `results/redesigned_osse_meanstate_comparison.json`

- [ ] **Step 5: Commit Task 3**

Run:

```powershell
git add config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml scripts/compare_redesigned_osse_meanstate.py
git commit -m "exp: add redesigned OSSE mean-state comparison"
```

---

## Self-Review Checklist

- Spec coverage:
  - Operator sign diagnostic is Task 1.
  - Truth projection diagnostic is Task 2.
  - Mean-state controlled experiment is Task 3.
- No placeholders:
  - All tasks include concrete files, commands, expected outputs, and code blocks.
- Type consistency:
  - Diagnostics use `station x obs_time` matrices for observations.
  - Region diagnostics use one-dimensional region vectors.
  - All scripts write JSON under `results/`.
