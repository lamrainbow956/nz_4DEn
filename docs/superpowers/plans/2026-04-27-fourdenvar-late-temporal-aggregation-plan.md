# FourDEnVar Late Temporal Aggregation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move FourDEnVar temporal aggregation from pre-compressed Jacobian construction to the end of the observation-operator path, while keeping the current 3-hour regional state and solver structure intact.

**Architecture:** Reuse the validated hourly-response logic from `scripts/compare_dilution_compression.py`, extract it into a reusable FourDEnVar helper module, and let `cycling_fourdenvar.py` build an effective cycle operator as `H_eff = A H_hourly E` before calling the existing engine. The implementation is config-gated so the current path remains available for comparison.

**Tech Stack:** Python, NumPy, xarray, pytest, existing cycling FourDEnVar modules

---

### Task 1: Extract reusable hourly-response and late-aggregation helpers

**Files:**
- Create: `src/fourdenvar/late_temporal_aggregation.py`
- Modify: `src/tests/test_fourdenvar_raw_observation_path.py`
- Modify: `scripts/compare_dilution_compression.py`

- [ ] **Step 1: Write the failing tests for the reusable helper API**

Add these tests to `src/tests/test_fourdenvar_raw_observation_path.py`:

```python
import numpy as np
import xarray as xr

from fourdenvar.late_temporal_aggregation import (
    aggregate_hourly_obs_to_cycle_space,
    build_cycle_observation_aggregation_matrix,
)


def test_build_cycle_observation_aggregation_matrix_groups_three_hours():
    obs_hours = [1, 2, 3, 4, 5, 6]
    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=obs_hours,
        sub_daily_agg="3h",
        n_stations=2,
    )

    assert matrix.shape == (4, 12)
    expected = np.array(
        [
            [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1],
        ],
        dtype=float,
    )
    np.testing.assert_allclose(matrix, expected)


def test_aggregate_hourly_obs_to_cycle_space_preserves_station_order():
    hourly = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
            [6.0, 60.0],
        ]
    )

    aggregated = aggregate_hourly_obs_to_cycle_space(
        hourly_obs=hourly,
        obs_hours=[1, 2, 3, 4, 5, 6],
        sub_daily_agg="3h",
    )

    np.testing.assert_allclose(
        aggregated,
        np.array(
            [
                [6.0, 60.0],
                [15.0, 150.0],
            ]
        ),
    )
```

- [ ] **Step 2: Run the targeted tests to verify they fail**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q
```

Expected: FAIL with `ModuleNotFoundError` or `ImportError` for `fourdenvar.late_temporal_aggregation`.

- [ ] **Step 3: Implement the reusable helper module**

Create `src/fourdenvar/late_temporal_aggregation.py` with:

```python
import numpy as np


def _parse_step_hours(step):
    step_str = str(step).strip().lower()
    if step_str.endswith("h"):
        step_str = step_str[:-1]
    return int(float(step_str))


def build_cycle_observation_aggregation_matrix(obs_hours, sub_daily_agg, n_stations):
    step_hours = _parse_step_hours(sub_daily_agg)
    obs_hours = [int(hour) for hour in obs_hours]
    n_hourly = len(obs_hours) * int(n_stations)

    bucket_ids = [(hour - 1) // step_hours for hour in obs_hours]
    n_buckets = max(bucket_ids) + 1 if bucket_ids else 0
    matrix = np.zeros((n_buckets * int(n_stations), n_hourly), dtype=float)

    for obs_idx, bucket_id in enumerate(bucket_ids):
        for station_idx in range(int(n_stations)):
            row = bucket_id * int(n_stations) + station_idx
            col = obs_idx * int(n_stations) + station_idx
            matrix[row, col] = 1.0

    return matrix


def aggregate_hourly_obs_to_cycle_space(hourly_obs, obs_hours, sub_daily_agg):
    hourly_obs = np.asarray(hourly_obs, dtype=float)
    if hourly_obs.ndim != 2:
        raise ValueError(f"Expected hourly_obs with shape (n_obs_hourly, n_station), got {hourly_obs.shape}")

    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=obs_hours,
        sub_daily_agg=sub_daily_agg,
        n_stations=hourly_obs.shape[1],
    )
    flattened = hourly_obs.reshape(-1)
    aggregated = matrix @ flattened
    return aggregated.reshape(-1, hourly_obs.shape[1])
```

Then replace the duplicated inline aggregation logic in `scripts/compare_dilution_compression.py` by importing and using this helper, instead of keeping another bespoke time-bucketing path there.

- [ ] **Step 4: Re-run the targeted tests**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fourdenvar/late_temporal_aggregation.py src/tests/test_fourdenvar_raw_observation_path.py scripts/compare_dilution_compression.py
git commit -m "feat: add late temporal aggregation helpers"
```

### Task 2: Build an hourly-native cycle operator and aggregate it late

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify: `src/tests/test_fourdenvar_raw_observation_path.py`
- Modify: `tests/test_fourdenvar/test_cycling_fourdenvar.py`

- [ ] **Step 1: Write the failing tests for the new cycle operator path**

Add these tests:

```python
import numpy as np

from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix
from fourdenvar.cycling_fourdenvar import build_late_temporal_cycle_operator


def test_build_late_temporal_cycle_operator_matches_manual_AHE():
    h_hourly_native = np.array(
        [
            [[1.0, 2.0], [10.0, 20.0]],
            [[3.0, 4.0], [30.0, 40.0]],
            [[5.0, 6.0], [50.0, 60.0]],
        ]
    )
    region_shape = np.eye(2)
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=2,
    )

    result = build_late_temporal_cycle_operator(
        hourly_native_operator=h_hourly_native,
        observation_aggregation=aggregation,
        region_shape_operator=region_shape,
    )

    expected = np.array([[9.0, 12.0], [90.0, 120.0]])
    np.testing.assert_allclose(result, expected)


def test_build_late_temporal_cycle_operator_respects_nontrivial_region_shape():
    h_hourly_native = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )
    region_shape = np.array([[1.0], [2.0]])
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=2,
    )

    result = build_late_temporal_cycle_operator(
        hourly_native_operator=h_hourly_native,
        observation_aggregation=aggregation,
        region_shape_operator=region_shape,
    )

    np.testing.assert_allclose(result, np.array([[3.0], [6.0]]))
```

- [ ] **Step 2: Run the targeted tests to verify they fail**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q
```

Expected: FAIL because `build_late_temporal_cycle_operator` does not exist.

- [ ] **Step 3: Implement the cycle operator builder and config-gated path**

In `src/fourdenvar/cycling_fourdenvar.py`, add:

```python
def build_late_temporal_cycle_operator(hourly_native_operator, observation_aggregation, region_shape_operator):
    hourly_native_operator = np.asarray(hourly_native_operator, dtype=float)
    n_hourly_obs, n_stations, n_lag, n_native = hourly_native_operator.shape
    native_flat = hourly_native_operator.reshape(n_hourly_obs * n_stations, n_lag * n_native)
    projected = native_flat @ region_shape_operator
    return observation_aggregation @ projected
```

Then, in the cycle driver, add a config gate such as:

```python
if config.get("use_late_temporal_aggregation", False):
    # load or build hourly native response for this cycle
    # build observation aggregation A
    # build effective H_cycle = A H_hourly E
    # aggregate y_cycle with the same A
else:
    # existing path
```

For this first phase, keep:

- `x_prior = build_cycle_prior(cycle_hours, config)`
- the current regional state dimension
- the current engine call signature

The new code should produce an aggregated `H_cycle` and aggregated `y_cycle` before entering `engine.run(...)`.

- [ ] **Step 4: Re-run the targeted tests**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fourdenvar/cycling_fourdenvar.py src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py
git commit -m "feat: add late temporal cycle operator path"
```

### Task 3: Preserve or expose hourly native response in Jacobian construction

**Files:**
- Modify: `src/construct_jacobian.py`
- Modify: `src/tests/test_fourdenvar_jacobian_validation.py`

- [ ] **Step 1: Write the failing tests for hourly-response preservation**

Add:

```python
import numpy as np
import xarray as xr

from construct_jacobian import build_hourly_native_response_for_cycle


def test_build_hourly_native_response_for_cycle_preserves_hourly_time_axis():
    dilution = xr.DataArray(
        np.ones((1, 2, 6, 3)),
        dims=("obs_time", "station", "time", "grid"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW", "YC"],
            "time": np.arange(6),
            "grid": np.arange(3),
        },
        name="dilution",
    )

    out = build_hourly_native_response_for_cycle(dilution)
    assert out.shape == (1, 2, 6, 3)
```

- [ ] **Step 2: Run the targeted tests to verify they fail**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_jacobian_validation.py -q
```

Expected: FAIL because `build_hourly_native_response_for_cycle` does not exist.

- [ ] **Step 3: Implement the hourly native response helper**

In `src/construct_jacobian.py`, add a helper with the narrow responsibility:

```python
def build_hourly_native_response_for_cycle(dilution):
    response = dilution.fillna(0)
    return response.transpose("obs_time", "station", "time", "grid")
```

Then update the Jacobian-construction path so the hourly native response remains available to cycling,
instead of only exposing the already `resample(...).sum()` compressed product.

Do not remove the old pre-aggregated path yet. Keep both available behind a clear call boundary so
cycling can opt into the late-aggregation route.

- [ ] **Step 4: Re-run the targeted tests**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_jacobian_validation.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/construct_jacobian.py src/tests/test_fourdenvar_jacobian_validation.py
git commit -m "feat: preserve hourly native jacobian response"
```

### Task 4: Add cycle diagnostics for hourly-vs-aggregated operator behavior

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify: `tests/test_fourdenvar/test_cycling_fourdenvar.py`

- [ ] **Step 1: Write the failing diagnostics test**

Add:

```python
import numpy as np

from fourdenvar.cycling_fourdenvar import summarize_late_temporal_diagnostics


def test_summarize_late_temporal_diagnostics_reports_rmse():
    hourly = np.array([[1.0, 2.0], [3.0, 4.0]])
    aggregated = np.array([[1.0, 2.5]])

    summary = summarize_late_temporal_diagnostics(hourly_hx=hourly, aggregated_hx=aggregated)

    assert "rmse" in summary
    assert summary["n_hourly_values"] == 4
```

- [ ] **Step 2: Run the targeted test to verify it fails**

Run:

```bash
python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: FAIL because `summarize_late_temporal_diagnostics` does not exist.

- [ ] **Step 3: Implement minimal diagnostics**

Add to `src/fourdenvar/cycling_fourdenvar.py`:

```python
def summarize_late_temporal_diagnostics(hourly_hx, aggregated_hx):
    hourly_hx = np.asarray(hourly_hx, dtype=float)
    aggregated_hx = np.asarray(aggregated_hx, dtype=float)
    return {
        "n_hourly_values": int(hourly_hx.size),
        "n_aggregated_values": int(aggregated_hx.size),
        "rmse": float(np.sqrt(np.mean(np.square(aggregated_hx.reshape(-1))))),
    }
```

Then save a cycle-local diagnostics payload when `use_late_temporal_aggregation` is enabled.
At minimum include:

- hourly `Hx` before aggregation
- aggregated `Hx`
- aggregated `y`
- a summary block

- [ ] **Step 4: Re-run the targeted tests**

Run:

```bash
python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fourdenvar/cycling_fourdenvar.py tests/test_fourdenvar/test_cycling_fourdenvar.py
git commit -m "feat: add late temporal aggregation diagnostics"
```

### Task 5: Real-run validation on the priorcov rawobs config

**Files:**
- Modify: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml`
- Modify: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Add the config gate**

Set the config explicitly:

```yaml
use_late_temporal_aggregation: true
```

Do not alter:

- `flux_scale`
- `B_scale_static`
- `B_scale_flow`
- region-map settings

- [ ] **Step 2: Run the real cycle-level validation**

Run:

```bash
python src/run_inversion.py -c config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml
```

Expected:

- exit code `0`
- cycling completes
- no shape mismatch in the late aggregation path
- cycle diagnostics are written for the new path

- [ ] **Step 3: Recompute the cycle_001 comparison**

Run:

```bash
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- exit code `0`
- updated `results/dilution_comparison_cycle001_s500_b4_priorcov.json`
- updated `results/dilution_comparison_cycle001_s500_b4_priorcov.nc`
- updated `results/dilution_comparison_cycle001_s500_b4_priorcov.png`

- [ ] **Step 4: Add a short result note**

Append a short note to `docs/4denvar_optimization_results.md` describing:

- whether the late temporal aggregation path reduced the prior `raw_vs_time` mismatch
- whether the remaining error is still assimilation-relevant
- that prior-flux time averaging has intentionally not yet been changed

- [ ] **Step 5: Final verification**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py src/tests/test_fourdenvar_jacobian_validation.py tests/test_fourdenvar/test_cycling_fourdenvar.py tests/test_scripts/test_compare_dilution_compression.py -q
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- all targeted tests PASS
- inversion run exits `0`
- comparator run exits `0`
- diagnostics and comparison artifacts exist

- [ ] **Step 6: Commit**

```bash
git add config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml docs/4denvar_optimization_results.md
git commit -m "feat: enable late temporal aggregation for fourdenvar"
```

## Self-Review

- Spec coverage:
  - minimal-intrusion path: Tasks 1-4
  - keep 3-hour state and existing solver structure: Tasks 2 and 3
  - preserve hourly native response: Task 3
  - add observation-space late aggregation: Tasks 1 and 2
  - diagnostics proving the change: Tasks 4 and 5
  - do not mix prior-flux time refactor: Task 5 explicitly preserves current flux-time treatment
- Placeholder scan:
  - no `TODO`, `TBD`, or unspecified commands remain
- Type consistency:
  - helper names are introduced before later tasks depend on them
