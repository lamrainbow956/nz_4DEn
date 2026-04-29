# FourDEnVar 1h Observation Prerequisites Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decouple observation-timeline length, cycle observation-step count, and operator lag-bin count so a scientifically valid redesigned-OSSE `1h` observation experiment can be run.

**Architecture:** Replace the current reliance on compressed monthly Jacobian metadata for monthly observation length, and split the current overloaded `window_length` semantics into separate controls for cycle observation span and operator lag support. Preserve the existing `3h` redesigned-OSSE behavior while enabling a future `1h` experiment.

**Tech Stack:** Python, existing hourly-native FourDEnVar runtime, YAML config updates, targeted pytest coverage, existing redesigned-OSSE baseline config.

---

### Task 1: Separate Monthly Observation Timeline Length From Jacobian Metadata

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Test: targeted FourDEnVar runtime tests

- [ ] **Step 1: Add failing tests**

Cover:

- monthly `n_time_steps` comes from observation timeline when running the hourly-native path
- compressed Jacobian `obs_time=248` no longer silently constrains a future `1h` observation experiment

- [ ] **Step 2: Implement timeline resolution**

Change runtime logic so the monthly observation-step count is derived from the actual observation product or observation timeline, not from the compressed Jacobian file metadata.

- [ ] **Step 3: Re-run tests**

Confirm the new logic passes and does not break the existing `3h` baseline semantics.


### Task 2: Split Cycle Observation Span From Operator Lag Support

**Files:**
- Modify: `src/fourdenvar/cycling_fourdenvar.py`
- Modify if needed: `src/fourdenvar/hourly_native_response.py`
- Test: `src/tests/test_fourdenvar_raw_observation_path.py` or a new focused test file

- [ ] **Step 1: Add failing tests**

Cover:

- cycle observation-step count can be configured independently from operator lag-bin count
- `3h` baseline remains equivalent to current behavior
- a future `1h` config can express `24` cycle observation steps with `24` lag bins

- [ ] **Step 2: Implement explicit controls**

Introduce explicit runtime semantics such as:

- `cycle_obs_window_steps`
- `operator_lag_bins`

and remove the assumption that one `window_length` value must control both.

- [ ] **Step 3: Re-run tests**

Confirm the new control split passes and preserves current `3h` behavior.


### Task 3: Add A Minimal `1h` Redesigned-OSSE Config Skeleton

**Files:**
- Add: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_1hobs.yml`

- [ ] **Step 1: Create the config skeleton**

Base it on the current redesigned-OSSE baseline and set:

- `obs_agg: 1h`
- `sub_daily_agg: 1h`
- full-hour `obs_hours`
- explicit monthly/cycle/operator timing controls from Task 2
- distinct `biosynthType`
- distinct experiment `name`

- [ ] **Step 2: Sanity-check the config**

Confirm:

- the timing controls are internally consistent for a `24h` cycle and `24h` lag support
- redesigned truth path remains unchanged
- no legacy runtime path is reintroduced


### Task 4: Verification On The Existing `3h` Baseline

**Files:**
- Uses existing redesigned-OSSE baseline config

- [ ] **Step 1: Run targeted verification**

Confirm the existing redesigned-OSSE `3h` baseline still computes:

- monthly observation count `248`
- cycle observation-step count `8`
- operator lag-bin count `8`

- [ ] **Step 2: Verify runtime shape expectations**

Check a real cycle artifact or diagnostics to confirm the current effective `40 x 15` state semantics remain intact.


### Task 5: Document The Prerequisite Outcome

**Files:**
- Update: `docs/4denvar_optimization_results.md` only if needed

- [ ] **Step 1: Add a short note if the runtime semantics changed materially**

Document that:

- `1h` observation support required decoupling of monthly timeline, cycle observation steps, and operator lag bins
- this was a prerequisite change, not yet the experiment result itself

- [ ] **Step 2: Commit**

```bash
git add -- <modified runtime files> <tests> <1h config skeleton> <optional doc note>
git commit -m "refactor: decouple timing controls for 1h redesigned OSSE"
```


### Task 6: Final Verification

**Files:**
- Verify modified runtime and config only

- [ ] **Step 1: Run targeted pytest coverage**

Run the runtime tests added or updated in Tasks 1-2.

- [ ] **Step 2: Reconfirm baseline semantics**

Verify the existing redesigned-OSSE `3h` run still retains its original scientific meaning.

- [ ] **Step 3: Record the key conclusion**

End with one explicit answer:

- whether the codebase is now ready for a scientifically valid redesigned-OSSE `1h` observation rerun
