# FourDEnVar Hourly Native Hard-Cut Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the compressed Jacobian runtime path from FourDEnVar and make hourly native response the only supported observation-operator source in the main assimilation chain.

**Architecture:** The runtime cycle path will always build hourly native response, always aggregate in observation space, and always use source-consistent post-processing products. The old compressed runtime branch and its config switches will be removed from FourDEnVar runtime behavior rather than left as dormant alternatives.

**Tech Stack:** Python, xarray, NumPy, pytest, existing FourDEnVar cycling/post-process modules.

---

### Task 1: Remove Runtime Branching In `cycling_fourdenvar.py`

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Test: `tests/test_fourdenvar/test_cycling_fourdenvar.py`

- [ ] **Step 1: Write the failing tests**

Add or update tests so FourDEnVar runtime no longer accepts the compressed branch as normal behavior.

```python
def test_cycling_fourdenvar_always_labels_hourly_native_response(monkeypatch):
    captured = {}

    class FakeEngine:
        def __init__(self, config):
            captured["config"] = dict(config)

        def run(self, x_prior, H, y, R, B_static, B_flow, bias_models=None):
            return SimpleNamespace(
                x_final=x_prior,
                n_iterations=0,
                J_history=np.array([0.0]),
                J_prior=0.0,
                J_posterior=0.0,
                y_obs=np.array(y, copy=True),
                y_prior=np.zeros_like(y, dtype=float),
                y_posterior=np.zeros_like(y, dtype=float),
            )

    # patch helpers exactly as existing late-temporal tests do
    # but omit use_late_temporal_aggregation/use_raw_observation_operator from config

    cycling.cycling_fourdenvar(config_without_old_switches, str(root))

    assert captured["config"]["observation_operator_source_path"] == "hourly_native_response"
    assert "use_raw_observation_operator" not in captured["config"]


def test_cycling_fourdenvar_rejects_removed_runtime_switches(monkeypatch):
    config = {
        "name": "test_2023_08",
        "use_late_temporal_aggregation": False,
    }

    with pytest.raises(ValueError, match="deprecated FourDEnVar runtime switch"):
        cycling.cycling_fourdenvar(config, str(root))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected:
- FAIL because runtime still allows compressed-branch behavior or ignores the removed switches.

- [ ] **Step 3: Write the minimal implementation**

In `src/fourdenvar/cycling_fourdenvar.py`:

- Remove the compressed-path runtime branch.
- Remove `COMPRESSED_JACOBIAN_SOURCE_PATH` from active runtime logic.
- Always build `region_shape_operator`, `native_state_flux`, `hourly_local_h`, `H_cycle_native`, `observation_aggregation`, `H_cycle`, and aggregated `y_cycle`.
- Add an explicit config validation guard near the top of `cycling_fourdenvar()`:

```python
removed_switches = []
for key in ("use_late_temporal_aggregation", "use_raw_observation_operator"):
    if key in config:
        removed_switches.append(key)
if removed_switches:
    raise ValueError(
        "deprecated FourDEnVar runtime switch(s): "
        + ", ".join(removed_switches)
        + ". Hourly native response is now the only supported runtime path."
    )
```

And hard-code:

```python
source_path = HOURLY_NATIVE_RESPONSE_SOURCE_PATH
```

with no runtime fallback to the compressed path.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest tests/test_fourdenvar/test_cycling_fourdenvar.py -q
```

Expected:
- PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_fourdenvar/test_cycling_fourdenvar.py src/fourdenvar/cycling_fourdenvar.py
git commit -m "refactor: hard-cut fourdenvar cycle path to hourly native response"
```


### Task 2: Remove Engine-Level Compressed/Raw Branching

**Files:**
- Modify: `src/fourdenvar/engine.py`
- Test: `src/tests/test_fourdenvar_raw_observation_path.py`

- [ ] **Step 1: Write the failing tests**

Update the engine test surface so it validates a single effective operator path rather than raw/compressed branching.

```python
def test_engine_run_uses_effective_hourly_native_operator_without_runtime_switch():
    captured = {}

    class FakeCostFunction:
        def __init__(self, H, y, R, B, x_b, **kwargs):
            captured["H"] = np.array(H, copy=True)
            self.H = np.array(H, copy=True)

    engine = engine_module.FourDEnVarEngine(
        {
            "observation_operator_source_path": "hourly_native_response",
        }
    )

    result = engine.run(
        x_prior=x_prior,
        H=expected_h,
        y=observations,
        R=np.eye(2),
        B_static=np.ones(2),
        B_flow=np.ones(2),
    )

    np.testing.assert_allclose(captured["H"], expected_h)
    np.testing.assert_allclose(result.y_prior, expected_h.dot(regional_state.reshape(-1)))
```

Remove expectations that depend on:

- `use_raw_observation_operator`
- `raw_observation_operator`
- `raw_observation_aggregation`
- `region_shape_operator`

as engine-level runtime switches.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q
```

Expected:
- FAIL because the engine still contains the old branch logic.

- [ ] **Step 3: Write the minimal implementation**

In `src/fourdenvar/engine.py`:

- Remove branching on `use_raw_observation_operator`.
- Treat the incoming `H` from cycling as the single effective operator.
- Keep diagnostics and cost-function evaluation behavior unchanged apart from removing the branch.

The core shape should reduce to:

```python
H_effective = np.asarray(H, dtype=float)
```

and all downstream cost / diagnostics should use that directly.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_fourdenvar_raw_observation_path.py -q
```

Expected:
- PASS

- [ ] **Step 5: Commit**

```bash
git add src/tests/test_fourdenvar_raw_observation_path.py src/fourdenvar/engine.py
git commit -m "refactor: simplify fourdenvar engine to single operator path"
```


### Task 3: Hard-Cut Post-Process To Source-Consistent Hourly Products

**Files:**
- Modify: `src/post_process.py`
- Test: `src/tests/test_post_process_regional_lat_lon.py`

- [ ] **Step 1: Write the failing tests**

Extend post-process coverage so FourDEnVar hourly-native runs are the only supported source-consistent path.

```python
def test_rawobs_hourly_post_process_stitches_cycle_diagnostics_without_old_switches():
    config = {
        "use_cycling": True,
        "use_regional_aggregation": True,
        # no use_late_temporal_aggregation / use_raw_observation_operator keys
    }

    # create cycle_001/diagnostics.nc with y_obs/y_prior/y_posterior
    # create synthetic observation template

    post_process(2023, 8, config)

    with xr.open_dataset(run_dir / "post_observations.nc") as ds:
        np.testing.assert_allclose(ds["dat_X"].values, expected_cycle_stitched_values)
```

Also add a rejection test:

```python
def test_post_process_rejects_removed_fourdenvar_runtime_switches():
    config = {"use_late_temporal_aggregation": True}
    with pytest.raises(ValueError, match="deprecated FourDEnVar runtime switch"):
        post_process(2023, 8, config)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_post_process_regional_lat_lon.py -q
```

Expected:
- FAIL because post-process still depends on the old runtime switches or compressed recomputation fallback.

- [ ] **Step 3: Write the minimal implementation**

In `src/post_process.py`:

- Add the same removed-switch validation used by cycling.
- Make cycle-diagnostic stitching the only supported FourDEnVar observation-product path for hourly-native runs.
- Remove compressed-Jacobian recomputation as the primary path for FourDEnVar mainline observation products.

Keep helper structure roughly like:

```python
def _validate_removed_fourdenvar_switches(config):
    ...

def _save_hourly_native_cycle_diagnostic_observation_products(config, observation_template):
    ...
```

and call that before any compressed Jacobian fallback logic. If non-FourDEnVar utilities still rely on `_compute_model_observations()`, keep the helper but do not treat it as the FourDEnVar mainline source.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_post_process_regional_lat_lon.py -q
```

Expected:
- PASS

- [ ] **Step 5: Commit**

```bash
git add src/post_process.py src/tests/test_post_process_regional_lat_lon.py
git commit -m "refactor: hard-cut fourdenvar post-process to hourly diagnostics"
```


### Task 4: Split Runtime Redistribution Semantics From State Semantics

**Files:**
- Modify: `src/utils/regional_aggregation.py`
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Test: `src/tests/test_utils/test_regional_aggregation.py`

- [ ] **Step 1: Write the failing tests**

Lock in the current fix so land-cell outputs do not collapse when rawobs/native-region runs write `post_flux_combined.nc`.

```python
def test_resolve_flux_redistribution_method_defaults_to_mean_for_native_region_maps():
    config = {
        "flux_aggregation_method": "sum",
        "region_map_file": "native_region_map.json",
    }
    assert resolve_flux_redistribution_method(config) == "mean"
```

and keep redistribution behavior checks:

```python
def test_distribute_regions_to_grid_by_prior_preserves_mean_scale():
    result = distribute_regions_to_grid_by_prior(..., aggregation_method="mean")
    assert np.isclose(result.mean(), regional_flux_value)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_utils/test_regional_aggregation.py -q
```

Expected:
- FAIL if redistribution is still tied directly to runtime state semantics.

- [ ] **Step 3: Write the minimal implementation**

In `src/utils/regional_aggregation.py`:

- Keep `resolve_flux_aggregation_method()` for internal state semantics.
- Keep `resolve_flux_redistribution_method()` as the land-cell-output policy.

In `src/fourdenvar/cycling_fourdenvar.py`:

- use `resolve_flux_redistribution_method(config)` in `combine_and_distribute_posterior()`
- do not reuse internal state semantics directly for distributed land-cell outputs.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_utils/test_regional_aggregation.py -q
```

Expected:
- PASS

- [ ] **Step 5: Commit**

```bash
git add src/utils/regional_aggregation.py src/fourdenvar/cycling_fourdenvar.py src/tests/test_utils/test_regional_aggregation.py
git commit -m "fix: preserve hourly-native posterior scale in land-cell outputs"
```


### Task 5: Remove Obsolete Runtime Fields From Main Configs

**Files:**
- Modify: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml`
- Modify: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs_compressed.yml`
- Modify: any other active FourDEnVar configs that still declare the removed runtime switches
- Test: `src/tests/test_run_inversion_flux_scale.py` if config-loading assertions exist there, otherwise add a small config validation test in an existing config-focused test file

- [ ] **Step 1: Write the failing test**

Add a config-level test that rejects removed runtime switches for FourDEnVar configs.

```python
def test_fourdenvar_config_rejects_removed_runtime_switches():
    config = {
        "method": "fourdenvar",
        "use_late_temporal_aggregation": True,
    }
    with pytest.raises(ValueError, match="deprecated FourDEnVar runtime switch"):
        validate_fourdenvar_runtime_config(config)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_run_inversion_flux_scale.py -q
```

Expected:
- FAIL because no explicit rejection exists yet.

- [ ] **Step 3: Write minimal implementation**

- Remove the two fields from mainline runtime configs.
- If keeping the compressed control config file around for archive reasons, rename or document it as deprecated rather than runnable.
- Add a small shared validation helper used before FourDEnVar runtime begins.

Example cleanup in config:

```yaml
# remove:
# use_raw_observation_operator: true
# use_late_temporal_aggregation: true
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_run_inversion_flux_scale.py -q
```

Expected:
- PASS

- [ ] **Step 5: Commit**

```bash
git add config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs_compressed.yml src/tests/test_run_inversion_flux_scale.py src/run_inversion.py
git commit -m "refactor: remove deprecated fourdenvar runtime switches"
```


### Task 6: Full Verification And Docs Update

**Files:**
- Modify: `docs/4denvar_optimization_results.md`
- Modify: any relevant runtime docs that still describe compressed runtime behavior as active

- [ ] **Step 1: Write the verification checklist into docs**

Add a concise section documenting:

- hourly-native-response is now the only FourDEnVar runtime source path,
- compressed Jacobian path is no longer supported for normal runtime,
- historical compressed results are archived only.

```md
## Runtime Path Status

Current FourDEnVar mainline uses hourly native response as the only supported runtime observation-operator source.
Historical compressed Jacobian runs are archived for comparison only and are not reproducible through the current mainline runtime.
```

- [ ] **Step 2: Run focused test suite**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest src/tests/test_fourdenvar_raw_observation_path.py tests/test_fourdenvar/test_cycling_fourdenvar.py src/tests/test_post_process_regional_lat_lon.py src/tests/test_utils/test_regional_aggregation.py -q
```

Expected:
- PASS

- [ ] **Step 3: Run fresh end-to-end verification**

Run:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml
```

Expected:
- `41` cycles complete
- top-level observation products are source-consistent
- cycle diagnostics indicate `hourly_native_response`

- [ ] **Step 4: Verify the old compressed path is no longer runnable**

Run one targeted negative test, for example:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs_compressed.yml
```

Expected:
- explicit failure due to removed runtime switches or deprecated compressed-path config

- [ ] **Step 5: Commit**

```bash
git add docs/4denvar_optimization_results.md
git commit -m "docs: mark hourly native response as sole fourdenvar runtime path"
```


## Self-Review

- Spec coverage:
  - single runtime path: Tasks 1-2
  - remove config switches: Task 5
  - source-consistent post-process: Task 3
  - preserve correct land-cell posterior scale: Task 4
  - verification on real OSSE config: Task 6
- Placeholder scan:
  - no `TODO`/`TBD`
  - each task contains concrete files, commands, and expected behavior
- Type consistency:
  - runtime validation helper and source-path naming use the same strings and config concepts throughout
