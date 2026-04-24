# FourDEnVar Raw-Jacobian Observation-Aggregation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a diagnostic and experimental FourDEnVar path that keeps the control state regional, computes concentrations with raw transport response, and aggregates only in observation space before evaluating the cost function.

**Architecture:** Deliver this in two stages. First build an offline comparator that quantifies the difference between the current compressed-Jacobian `H x` and a new `raw -> A` `H x` path for the same regional perturbation. Then add a limited-scope experimental operator chain centered on `S`, `H_raw`, `A`, and `R_agg`, without replacing the current production path.

**Tech Stack:** Python, `numpy`, `xarray`, existing FourDEnVar engine/cycling code, `pytest`, current regional aggregation helpers, existing Jacobian and observation preprocessing modules.

---

### Task 1: Add A Raw-vs-Compressed `H x` Comparator

**Files:**
- Create: `src/tests/test_raw_observation_operator.py`
- Create: `src/fourdenvar/raw_observation_operator.py`
- Check reference: `src/construct_jacobian.py`
- Check reference: `src/data/obs_preprocessor.py`
- Check reference: `src/utils/regional_aggregation.py`

- [ ] **Step 1: Write a failing test for a `3h` observation aggregator built from `1h` raw observations**

```python
import numpy as np

from fourdenvar.raw_observation_operator import build_time_aggregation_matrix


def test_build_time_aggregation_matrix_averages_three_raw_hours_into_one_window():
    obs_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T01:00:00",
            "2023-08-01T02:00:00",
            "2023-08-01T03:00:00",
            "2023-08-01T04:00:00",
            "2023-08-01T05:00:00",
        ],
        dtype="datetime64[ns]",
    )
    agg_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T03:00:00",
        ],
        dtype="datetime64[ns]",
    )

    A = build_time_aggregation_matrix(obs_hours, agg_hours)

    expected = np.array(
        [
            [1 / 3, 1 / 3, 1 / 3, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3],
        ]
    )
    np.testing.assert_allclose(A, expected)
```

- [ ] **Step 2: Write a failing test for a non-negative region template operator `S`**

```python
import numpy as np

from fourdenvar.raw_observation_operator import build_region_shape_operator


def test_build_region_shape_operator_uses_abs_reference_flux_inside_each_region():
    reference_flux = np.array([[-2.0, 1.0, 0.0, 4.0]])
    region_map = {"regions": [{"region_id": 0, "jacobian_indices": [0, 1]}, {"region_id": 1, "jacobian_indices": [2, 3]}]}

    S = build_region_shape_operator(reference_flux, region_map)

    expected = np.array(
        [
            [2 / 3, 0.0],
            [1 / 3, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(S, expected)
```

- [ ] **Step 3: Write a failing test for the `raw -> A` observation path**

```python
import numpy as np

from fourdenvar.raw_observation_operator import apply_raw_observation_operator


def test_apply_raw_observation_operator_aggregates_after_raw_concentration_calculation():
    x_prior_raw = np.array([10.0, 20.0, 30.0, 40.0])
    z = np.array([3.0, -2.0])
    S = np.array(
        [
            [0.75, 0.0],
            [0.25, 0.0],
            [0.0, 0.6],
            [0.0, 0.4],
        ]
    )
    H_raw = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    A = np.array(
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5],
        ]
    )

    result = apply_raw_observation_operator(x_prior_raw, z, S, H_raw, A)

    x_raw = x_prior_raw + S.dot(z)
    expected = A.dot(H_raw.dot(x_raw))
    np.testing.assert_allclose(result, expected)
```

- [ ] **Step 4: Run the new test file and confirm it fails because the module does not exist yet**

Run: `python -m pytest src/tests/test_raw_observation_operator.py -q`

Expected: `FAIL` with `ModuleNotFoundError` for `fourdenvar.raw_observation_operator`.

- [ ] **Step 5: Add the minimal operator module to satisfy the tests**

```python
import numpy as np


def build_time_aggregation_matrix(raw_times, agg_times):
    A = np.zeros((len(agg_times), len(raw_times)), dtype=float)
    for row, start in enumerate(agg_times):
        stop = start + np.timedelta64(3, "h") if len(agg_times) == 1 or row == len(agg_times) - 1 else agg_times[row + 1]
        members = np.where((raw_times >= start) & (raw_times < stop))[0]
        if members.size:
            A[row, members] = 1.0 / members.size
    return A


def build_region_shape_operator(reference_flux, region_map):
    region_defs = region_map["regions"]
    n_grid = reference_flux.shape[-1]
    n_regions = len(region_defs)
    S = np.zeros((n_grid, n_regions), dtype=float)
    template = np.abs(reference_flux).mean(axis=0)
    for col, region in enumerate(region_defs):
        indices = np.asarray(region["jacobian_indices"], dtype=int)
        weights = template[indices]
        if np.allclose(weights.sum(), 0.0):
            weights = np.ones(indices.size, dtype=float)
        S[indices, col] = weights / weights.sum()
    return S


def apply_raw_observation_operator(x_prior_raw, z, S, H_raw, A):
    x_raw = np.asarray(x_prior_raw, dtype=float) + np.asarray(S, dtype=float).dot(np.asarray(z, dtype=float))
    y_hat_raw = np.asarray(H_raw, dtype=float).dot(x_raw)
    return np.asarray(A, dtype=float).dot(y_hat_raw)
```

- [ ] **Step 6: Re-run the new operator tests**

Run: `python -m pytest src/tests/test_raw_observation_operator.py -q`

Expected: `3 passed`.

- [ ] **Step 7: Commit the comparator scaffolding**

```bash
git add src/tests/test_raw_observation_operator.py src/fourdenvar/raw_observation_operator.py
git commit -m "feat: add raw observation operator comparator scaffolding"
```

### Task 2: Wire A Diagnostic Comparator Around Current Inputs

**Files:**
- Modify: `src/tests/test_raw_observation_operator.py`
- Modify: `src/fourdenvar/raw_observation_operator.py`
- Create: `scripts/compare_compressed_vs_raw_hx.py`
- Check reference: `src/fourdenvar/cycling_fourdenvar.py`
- Check reference: `src/util_funcs.py`
- Check reference: `src/construct_jacobian.py`

- [ ] **Step 1: Add a failing test for transforming `R_raw` into `R_agg`**

```python
import numpy as np

from fourdenvar.raw_observation_operator import aggregate_observation_covariance


def test_aggregate_observation_covariance_uses_A_R_A_transpose():
    A = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    R_raw = np.diag([4.0, 4.0, 9.0])

    result = aggregate_observation_covariance(A, R_raw)

    expected = A.dot(R_raw).dot(A.T)
    np.testing.assert_allclose(result, expected)
```

- [ ] **Step 2: Add a failing test for comparing old and new `H x` paths on the same perturbation**

```python
import numpy as np

from fourdenvar.raw_observation_operator import compare_hx_paths


def test_compare_hx_paths_reports_zero_when_old_and_new_predictions_match():
    comparison = compare_hx_paths(
        old_hx=np.array([1.0, 2.0, 3.0]),
        new_hx=np.array([1.0, 2.0, 3.0]),
    )

    assert comparison["rmse"] == 0.0
    assert comparison["max_abs_diff"] == 0.0
```

- [ ] **Step 3: Run the focused tests and confirm the missing functions fail**

Run: `python -m pytest src/tests/test_raw_observation_operator.py -k "covariance or compare_hx_paths" -q`

Expected: `FAIL` with missing function errors.

- [ ] **Step 4: Implement covariance aggregation and comparison helpers**

```python
def aggregate_observation_covariance(A, R_raw):
    A = np.asarray(A, dtype=float)
    R_raw = np.asarray(R_raw, dtype=float)
    return A.dot(R_raw).dot(A.T)


def compare_hx_paths(old_hx, new_hx):
    old_hx = np.asarray(old_hx, dtype=float)
    new_hx = np.asarray(new_hx, dtype=float)
    diff = new_hx - old_hx
    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mean_bias": float(np.mean(diff)),
    }
```

- [ ] **Step 5: Create a runnable comparator script for one config and one month**

```python
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from fourdenvar.raw_observation_operator import compare_hx_paths
from util_funcs import configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    config = configure(args.year, args.month, config)

    old_hx = np.load(Path(config["output_dir"]) / config["name"] / "diagnostics" / "old_hx.npy")
    new_hx = np.load(Path(config["output_dir"]) / config["name"] / "diagnostics" / "new_hx.npy")
    summary = compare_hx_paths(old_hx=old_hx, new_hx=new_hx)

    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Re-run the comparator test file**

Run: `python -m pytest src/tests/test_raw_observation_operator.py -q`

Expected: all operator tests pass, now including covariance aggregation and path comparison.

- [ ] **Step 7: Commit the diagnostic comparator layer**

```bash
git add src/tests/test_raw_observation_operator.py src/fourdenvar/raw_observation_operator.py scripts/compare_compressed_vs_raw_hx.py
git commit -m "feat: add compressed-vs-raw hx comparator"
```

### Task 3: Add An Experimental Raw-Observation FourDEnVar Path

**Files:**
- Create: `src/tests/test_fourdenvar_raw_observation_path.py`
- Modify: `src/fourdenvar/engine.py`
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify: `src/construct_flux_vec.py`
- Modify: `src/construct_jacobian.py`
- Modify: `src/utils/regional_aggregation.py`
- Check reference: `src/bayesinv.py`

- [ ] **Step 1: Add a failing engine-level test for `A H_raw S`**

```python
import numpy as np

from fourdenvar.engine import FourDEnVarEngine


def test_engine_observation_term_uses_A_Hraw_S_when_enabled():
    engine = FourDEnVarEngine()
    state = np.array([1.0, -2.0])
    S = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    H_raw = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_raw = np.array([4.0, 5.0])
    x_prior_raw = np.array([10.0, 20.0, 30.0])
    R_raw = np.diag([1.0, 1.0])

    innovation = engine.compute_raw_observation_innovation(
        z=state,
        x_prior_raw=x_prior_raw,
        H_raw=H_raw,
        S=S,
        A=A,
        y_raw=y_raw,
        R_raw=R_raw,
    )

    expected = A.dot(y_raw) - A.dot(H_raw.dot(x_prior_raw + S.dot(state)))
    np.testing.assert_allclose(innovation, expected)
```

- [ ] **Step 2: Add a failing cycling-level test that the experimental path preserves regional state**

```python
import numpy as np

from fourdenvar.cycling_fourdenvar import expand_regional_state_to_raw_flux


def test_expand_regional_state_to_raw_flux_uses_same_S_for_forward_and_output():
    x_prior_raw = np.array([2.0, 4.0, 8.0])
    z = np.array([1.5, -1.0])
    S = np.array([[1.0, 0.0], [0.0, 0.25], [0.0, 0.75]])

    raw_flux = expand_regional_state_to_raw_flux(x_prior_raw, z, S)

    np.testing.assert_allclose(raw_flux, x_prior_raw + S.dot(z))
```

- [ ] **Step 3: Run the new raw-path tests and confirm they fail**

Run: `python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q`

Expected: `FAIL` because the experimental path helpers do not exist yet.

- [ ] **Step 4: Add engine helpers for raw-observation innovation and transformed covariance**

```python
class FourDEnVarEngine:
    def compute_raw_observation_innovation(self, z, x_prior_raw, H_raw, S, A, y_raw, R_raw):
        x_raw = np.asarray(x_prior_raw, dtype=float) + np.asarray(S, dtype=float).dot(np.asarray(z, dtype=float))
        y_hat_raw = np.asarray(H_raw, dtype=float).dot(x_raw)
        y_agg = np.asarray(A, dtype=float).dot(np.asarray(y_raw, dtype=float))
        y_hat_agg = np.asarray(A, dtype=float).dot(y_hat_raw)
        R_agg = np.asarray(A, dtype=float).dot(np.asarray(R_raw, dtype=float)).dot(np.asarray(A, dtype=float).T)
        self._last_R_agg = R_agg
        return y_agg - y_hat_agg
```

- [ ] **Step 5: Add a cycling helper that expands regional state with the same operator used by the forward path**

```python
def expand_regional_state_to_raw_flux(x_prior_raw, z, S):
    x_prior_raw = np.asarray(x_prior_raw, dtype=float)
    z = np.asarray(z, dtype=float)
    S = np.asarray(S, dtype=float)
    return x_prior_raw + S.dot(z)
```

- [ ] **Step 6: Add an explicit experimental config switch and keep the current path as default**

```python
use_raw_observation_operator = bool(config.get("use_raw_observation_operator", False))

if use_raw_observation_operator:
    S = build_region_shape_operator(reference_flux, region_map)
    A = build_time_aggregation_matrix(raw_obs_time, agg_obs_time)
    innovation = engine.compute_raw_observation_innovation(
        z=state,
        x_prior_raw=x_prior_raw,
        H_raw=H_raw,
        S=S,
        A=A,
        y_raw=y_raw,
        R_raw=R_raw,
    )
else:
    innovation = existing_innovation_path(...)
```

- [ ] **Step 7: Re-run the raw-path tests**

Run: `python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q`

Expected: `2 passed`.

- [ ] **Step 8: Commit the experimental raw-observation path**

```bash
git add src/tests/test_fourdenvar_raw_observation_path.py src/fourdenvar/engine.py src/fourdenvar/cycling_fourdenvar.py src/construct_flux_vec.py src/construct_jacobian.py src/utils/regional_aggregation.py
git commit -m "feat: add experimental raw-observation fourdenvar path"
```

### Task 4: Verify On A Real Workflow And Record The Limits

**Files:**
- Create: `tests/test_scripts/test_compare_compressed_vs_raw_hx.py`
- Modify: `scripts/compare_compressed_vs_raw_hx.py`
- Modify: `docs/4denvar_optimization_results.md`
- Check reference: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml`

- [ ] **Step 1: Add a failing test for the comparator script output schema**

```python
import json

from scripts.compare_compressed_vs_raw_hx import main


def test_compare_script_writes_summary_json(monkeypatch, tmp_path):
    out_path = tmp_path / "summary.json"
    config_path = tmp_path / "config.yml"
    config_path.write_text("name: demo\noutput_dir: ./results/\n", encoding="utf-8")

    monkeypatch.setattr(
        "scripts.compare_compressed_vs_raw_hx.configure",
        lambda year, month, config: config,
    )
    monkeypatch.setattr(
        "scripts.compare_compressed_vs_raw_hx.load_old_and_new_hx",
        lambda config: ([1.0, 2.0], [1.5, 2.5]),
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "compare_compressed_vs_raw_hx.py",
            "--config",
            str(config_path),
            "--year",
            "2023",
            "--month",
            "8",
            "--output",
            str(out_path),
        ],
    )

    main()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["config_name"] == "demo"
    assert payload["year"] == 2023
    assert payload["month"] == 8
    assert "rmse" in payload
    assert "max_abs_diff" in payload
    assert "mean_bias" in payload
```

- [ ] **Step 2: Run the script test and confirm the current script shape is incomplete**

Run: `python -m pytest tests/test_scripts/test_compare_compressed_vs_raw_hx.py -q`

Expected: initial `FAIL` because the script does not yet expose a stable `load_old_and_new_hx` seam or guarantee the required JSON summary keys.

- [ ] **Step 3: Tighten the comparator script output to include the key diagnostics**

```python
summary = {
    "config_name": config["name"],
    "year": args.year,
    "month": args.month,
    "rmse": comparison["rmse"],
    "max_abs_diff": comparison["max_abs_diff"],
    "mean_bias": comparison["mean_bias"],
    "n_obs_raw": int(len(new_hx)),
    "n_obs_agg": int(len(old_hx)),
}
Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
```

- [ ] **Step 4: Run the comparator on the real priorcov workflow**

Run: `python scripts/compare_compressed_vs_raw_hx.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml --year 2023 --month 8 --output results/raw_vs_compressed_hx_s500_b4_priorcov.json`

Expected: a JSON summary is written under `results/` with nonzero `rmse` if the pre-aggregation issue is real.

- [ ] **Step 5: Record the diagnostic result and experimental-path boundary in the docs**

```markdown
## Raw-vs-Compressed Observation Operator Diagnostic

The experimental comparator now reports the difference between:

- the legacy compressed-Jacobian `H x`
- the raw-transport-then-aggregate `H x`

The diagnostic result for `center60 / s500_b4 / priorcov` is stored in:

- `results/raw_vs_compressed_hx_s500_b4_priorcov.json`

This result should be used as the gate before promoting the experimental `use_raw_observation_operator` path into the main assimilation workflow.
```

- [ ] **Step 6: Re-run the new script test**

Run: `python -m pytest tests/test_scripts/test_compare_compressed_vs_raw_hx.py -q`

Expected: `1 passed`.

- [ ] **Step 7: Commit the verification and documentation**

```bash
git add tests/test_scripts/test_compare_compressed_vs_raw_hx.py scripts/compare_compressed_vs_raw_hx.py docs/4denvar_optimization_results.md results/raw_vs_compressed_hx_s500_b4_priorcov.json
git commit -m "docs: record raw-vs-compressed hx diagnostic"
```
