# Redesigned OSSE 1h Observation Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rerun the redesigned OSSE with hourly observations instead of 3-hourly observations, while keeping the hourly-native FourDEnVar operator, truth, state definition, and prior-coverage domain fixed, in order to test whether weak observation constraint is the main remaining cause of poor monthly flux recovery.

**Architecture:** Reuse the redesigned truth file and hourly-native operator, regenerate a dedicated hourly synthetic observation product, create a `1h` experiment config, rerun FourDEnVar, then compare the `1h` run against the existing redesigned-OSSE `3h` baseline using both observation-space and monthly-flux-space metrics.

**Tech Stack:** Python, YAML config variants, existing hourly-native synthetic-observation regeneration path, existing FourDEnVar runtime, xarray/NumPy comparison scripts, pytest only where helper logic changes.

---

### Task 1: Add The `1h` Redesigned-OSSE Config

**Files:**
- Add: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_1hobs.yml`

- [ ] **Step 1: Create the config**

Base it on:

- `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml`

Change only:

- `obs_agg: 1h`
- `sub_daily_agg: 1h`
- `obs_hours`: full hourly set `0..23`
- `biosynthType`: point to a dedicated `1h` synthetic observation file
- `name`: include an explicit `1hobs` label

- [ ] **Step 2: Sanity-check the config**

Confirm:

- redesigned truth path still points at `true_flux_osse_v2.nc`
- region map remains the `40-region` prior-coverage setup
- hourly-native FourDEnVar path remains the only runtime path
- no deprecated legacy Jacobian/runtime switches are reintroduced

- [ ] **Step 3: Commit**

```bash
git add -- config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_1hobs.yml
git commit -m "config: add redesigned OSSE 1h observation experiment"
```


### Task 2: Regenerate Hourly Synthetic Observations

**Files:**
- Reuse or minimally extend: `scripts/regenerate_synth_obs_hourly_native.py`
- Add or update tests only if script logic changes materially

- [ ] **Step 1: Generate the `1h` synthetic observation product**

Use:

- redesigned truth `true_flux_osse_v2.nc`
- hourly-native response
- hourly observation timestamps consistent with the new config

Target artifact:

- `input_dir/observations/synthetic/synth_Biome_CenW_OSSEv2_redesigned_1h.nc`

- [ ] **Step 2: Verify the observation file**

Check:

- file exists
- `dat_X` dimensions match `station x obs_time` expectations for `1h`
- statistics differ from the `3h` synthetic observation product in a way consistent with higher temporal resolution

- [ ] **Step 3: Commit**

If code or tests changed:

```bash
git add -- scripts/regenerate_synth_obs_hourly_native.py <any-new-tests>
git commit -m "feat: regenerate redesigned OSSE hourly observations"
```


### Task 3: Run The `1h` Observation Experiment

**Files:**
- Produces a new result directory only

- [ ] **Step 1: Run the experiment**

Run:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_1hobs.yml
```

- [ ] **Step 2: Verify runtime success**

Confirm:

- run exits successfully
- all cycles complete
- hourly-native response path remains enabled
- core top-level artifacts are written:
  - `prior_observations.nc`
  - `post_observations.nc`
  - `true_observations.nc`
  - `prior_flux_monthly_lat_lon.nc`
  - `post_flux_monthly_lat_lon.nc`
  - `true_flux_monthly_lat_lon.nc`


### Task 4: Produce A Baseline-vs-1h Comparison Summary

**Files:**
- Add: `results/redesigned_osse_1hobs_comparison.json`
- Optionally add or extend a lightweight comparison script if needed

- [ ] **Step 1: Compute summary metrics for both cases**

Compare:

- redesigned-OSSE `3h` baseline
- redesigned-OSSE `1h obs`

Metrics must include:

- observation-space `post RMSE`
- observation-space `post corr`
- monthly lat-lon flux `post RMSE`
- monthly lat-lon flux `post corr`
- `post mean_abs / true mean_abs`
- `J_posterior mean`

- [ ] **Step 2: Apply the decision rules**

Interpret results using the spec:

- does `1h obs` improve monthly flux recovery relative to the `3h` baseline?
- does it move monthly posterior RMSE below the prior monthly RMSE?
- if not, does strong observation fit persist while monthly flux remains poor?

- [ ] **Step 3: Save the summary artifact**

Write the comparison result to:

- `results/redesigned_osse_1hobs_comparison.json`


### Task 5: Document The Outcome

**Files:**
- Update: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Add a short results section**

Document:

- the `3h` baseline vs `1h obs` experiment
- the key observation-space metrics
- the key monthly-flux metrics
- the conclusion on whether weak observation constraint is the dominant remaining bottleneck

- [ ] **Step 2: Commit**

```bash
git add -- docs/4denvar_optimization_results.md results/redesigned_osse_1hobs_comparison.json
git commit -m "docs: summarize redesigned OSSE 1h observation experiment"
```


### Task 6: Final Verification

**Files:**
- Verify the new config, synthetic observation file, and comparison summary

- [ ] **Step 1: Re-run any helper tests added during implementation**

If helper logic changed, run the targeted pytest coverage.

- [ ] **Step 2: Reconfirm the experiment outputs**

Check that:

- the baseline result still serves as the `3h` reference
- the `1h` result directory exists and is complete
- the summary JSON is consistent with both result sets

- [ ] **Step 3: Record the key conclusion**

End with one explicit answer:

- whether increasing observation frequency is sufficient to improve monthly flux recovery, or whether the next priority should shift back to state dimension or regularization design
