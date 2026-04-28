# FourDEnVar Hourly Native Response Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `use_late_temporal_aggregation` consume a real hourly native response source instead of the already time-compressed Jacobian file, while preserving the current 3-hour regional state and solver structure.

**Architecture:** Keep the existing compressed Jacobian path as the control path, add an hourly-native-response source path in `construct_jacobian.py`, route cycling to consume that source when late temporal aggregation is enabled, and preserve explicit diagnostics proving which source path was used.

**Tech Stack:** Python, NumPy, xarray, pytest, existing cycling FourDEnVar modules

---

### Task 1: Define an explicit hourly-native-response source helper

**Files:**
- Modify: `src/construct_jacobian.py`
- Modify: `src/tests/test_fourdenvar_jacobian_validation.py`

- [ ] **Step 1: Add failing tests for source-level hourly response preservation**

Extend `src/tests/test_fourdenvar_jacobian_validation.py` with tests that verify:

- `build_hourly_native_response_for_cycle()` preserves the hourly `time` dimension
- the helper accepts both `DataArray` and `Dataset`
- the helper fills `NaN` with `0`

- [ ] **Step 2: Run targeted tests to confirm failure**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_jacobian_validation.py -q
```

Expected: FAIL until the helper behavior is fully implemented.

- [ ] **Step 3: Implement the helper as a real source boundary**

In `src/construct_jacobian.py`:

- keep the current compressed Jacobian output path unchanged
- define `build_hourly_native_response_for_cycle()` as the narrow source boundary for cycling
- make the helper return hourly native response in a stable dimension order, e.g.:
  - `obs_time`, `station`, `time`, `grid`

Do **not** remove the old `resample(...).sum()` path in this task.

- [ ] **Step 4: Re-run targeted tests**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_jacobian_validation.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/construct_jacobian.py src/tests/test_fourdenvar_jacobian_validation.py
git commit -m "feat: expose hourly native response source helper"
```

---

### Task 2: Add cycling-side source selection between compressed and hourly response

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify: `src/tests/test_fourdenvar_raw_observation_path.py`
- Modify: `tests/test_fourdenvar/test_cycling_fourdenvar.py`

- [ ] **Step 1: Add failing tests for explicit source-path selection**

Add tests that verify:

- when `use_late_temporal_aggregation` is `false`, cycling uses the compressed Jacobian path
- when `use_late_temporal_aggregation` is `true`, cycling uses the hourly native response helper
- the two paths are distinguishable in diagnostics/config wiring

- [ ] **Step 2: Run targeted tests to confirm failure**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: FAIL until cycling actually switches source paths.

- [ ] **Step 3: Implement explicit source selection**

In `src/fourdenvar/cycling_fourdenvar.py`:

- preserve current compressed path behavior for the control case
- when `use_late_temporal_aggregation` is enabled:
  - obtain hourly native response from the helper boundary
  - build `H_eff = A H_hourly E`
  - aggregate `y` with the same `A`
  - transform `R` as `A R A^T`

Do not change:

- regional state definition
- prior-flux time averaging
- engine architecture

- [ ] **Step 4: Re-run targeted tests**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fourdenvar/cycling_fourdenvar.py src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py
git commit -m "feat: route late temporal aggregation to hourly response source"
```

---

### Task 3: Make diagnostics prove which operator source was used

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify: `tests/test_fourdenvar/test_cycling_fourdenvar.py`

- [ ] **Step 1: Add failing diagnostics tests**

Add tests that verify cycle diagnostics include:

- source-path identity
- hourly `Hx`
- aggregated `Hx`
- aggregated `y`
- summary statistics

- [ ] **Step 2: Run targeted tests to confirm failure**

Run:

```bash
python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: FAIL until diagnostics distinguish compressed vs hourly source.

- [ ] **Step 3: Implement minimal source-aware diagnostics**

In `src/fourdenvar/cycling_fourdenvar.py`:

- extend the late-temporal diagnostics payload to include an explicit source label, e.g.:
  - `late_temporal_source_path = "hourly_native_response"`
- keep writing:
  - hourly `Hx`
  - aggregated `Hx`
  - aggregated `y`
  - summary metrics

The compressed path should remain separately identifiable as the baseline.

- [ ] **Step 4: Re-run targeted tests**

Run:

```bash
python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fourdenvar/cycling_fourdenvar.py tests/test_fourdenvar/test_cycling_fourdenvar.py
git commit -m "feat: label hourly native response diagnostics"
```

---

### Task 4: Real-run validation on priorcov rawobs config

**Files:**
- Modify: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml`
- Modify: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Ensure the config explicitly enables the new path**

Set or preserve:

```yaml
use_late_temporal_aggregation: true
```

Do not alter:

- `flux_scale`
- `B_scale_static`
- `B_scale_flow`
- region-map settings

- [ ] **Step 2: Run real inversion validation**

Run:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml
```

Expected:

- exit code `0`
- `41` cycles complete
- cycle diagnostics exist
- diagnostics explicitly indicate hourly native response source

- [ ] **Step 3: Re-run cycle-001 dilution comparison**

Run:

```bash
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- exit code `0`
- updated comparison JSON/NetCDF/PNG exist

Interpretation note:

- the offline comparator still measures the old compression chain itself
- it is not expected to shrink automatically just because the cycling source path changed

- [ ] **Step 4: Add a short result note**

Append to `docs/4denvar_optimization_results.md`:

- that the cycling path now uses hourly native response directly
- that compressed Jacobian remains the control path
- that comparator statistics still measure the old compression chain itself
- that prior-flux time averaging is intentionally unchanged

- [ ] **Step 5: Final verification**

Run:

```bash
python -m pytest src/tests/test_fourdenvar_jacobian_validation.py src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py tests/test_scripts/test_compare_dilution_compression.py -q
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml
python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1
```

Expected:

- all targeted tests PASS
- inversion run exits `0`
- comparator run exits `0`
- diagnostics clearly identify the hourly-native-response path

- [ ] **Step 6: Commit**

```bash
git add config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml docs/4denvar_optimization_results.md
git commit -m "feat: enable hourly native response path for fourdenvar"
```

---

## Self-Review

- Spec coverage:
  - explicit hourly-native-response source path: Tasks 1 and 2
  - compressed Jacobian retained only as control: Tasks 2 and 4
  - diagnostics proving source identity: Task 3
  - no prior-flux-time refactor mixed in: Task 4 note and scope
- Placeholder scan:
  - no `TODO`, `TBD`, or unspecified commands remain
- Type consistency:
  - source helper is introduced before cycling consumes it
  - diagnostics labels are added before real-run validation depends on them
