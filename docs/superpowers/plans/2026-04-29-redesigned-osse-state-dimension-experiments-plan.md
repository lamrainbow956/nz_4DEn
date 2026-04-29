# Redesigned OSSE State-Dimension Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a minimal state-dimension reduction experiment set on the redesigned OSSE to test whether excessive control freedom is the main reason monthly flux recovery still lags the prior.

**Architecture:** Keep the redesigned truth, redesigned synthetic observations, hourly-native FourDEnVar operator, and prior-coverage domain fixed. Change only the state dimension through time-bin reduction and optional region-count reduction, then compare observation-space fit and monthly flux recovery against the existing redesigned-OSSE baseline.

**Tech Stack:** Python, YAML config variants, existing hourly-native FourDEnVar runtime, existing prior-coverage and region-map assets, xarray/NumPy comparison scripts, pytest only where helper logic is added.

---

### Task 1: Add The `40 x 8` Redesigned-OSSE Config

**Files:**
- Add: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_t8.yml`

- [ ] **Step 1: Create the `40 x 8` config**

Base it on:

- `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml`

Change only:

- experiment `name`
- state-time bin settings needed to reduce from `15` to `8`
- any result-label strings needed to separate outputs

- [ ] **Step 2: Sanity-check the config**

Confirm:

- redesigned truth path still points at `true_flux_osse_v2.nc`
- redesigned synthetic obs source still points at `synth_Biome_CenW_OSSEv2_redesigned.nc`
- region map remains the `40-region` prior-coverage setup
- no deprecated FourDEnVar runtime switches were reintroduced

- [ ] **Step 3: Commit**

```bash
git add -- config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_t8.yml
git commit -m "config: add redesigned OSSE 40x8 state experiment"
```


### Task 2: Add The `24 x 8` Redesigned-OSSE Config

**Files:**
- Add: `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_r24_t8.yml`
- Reuse an existing 24-region map if compatible; only add a new one if required

- [ ] **Step 1: Identify the 24-region asset**

Prefer reusing an existing `24-region` map already compatible with the prior-coverage domain.

If no compatible map exists:

- create one deliberately
- keep naming explicit and aligned with the prior-coverage experiment

- [ ] **Step 2: Create the `24 x 8` config**

Base it on the redesigned-OSSE baseline config and change only:

- experiment `name`
- region map / region count
- state-time bin settings for `8` bins
- output/result labels

- [ ] **Step 3: Sanity-check the config**

Confirm:

- redesigned truth and synthetic obs still match Task 1
- region count, region map, and state-time settings are internally consistent
- the config remains on the hourly-native FourDEnVar path

- [ ] **Step 4: Commit**

```bash
git add -- config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_r24_t8.yml <any-new-region-map>
git commit -m "config: add redesigned OSSE 24x8 state experiment"
```


### Task 3: Run The `40 x 8` Experiment

**Files:**
- Produces a new result directory only

- [ ] **Step 1: Run the experiment**

Run:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_t8.yml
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


### Task 4: Run The `24 x 8` Experiment

**Files:**
- Produces a new result directory only

- [ ] **Step 1: Run the experiment**

Run:

```bash
python src/run_inversion.py -c config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_r24_t8.yml
```

- [ ] **Step 2: Verify runtime success**

Confirm the same success conditions as Task 3.


### Task 5: Produce A Unified Comparison Summary

**Files:**
- Add: `results/redesigned_osse_state_dim_comparison.json`
- Optionally add or extend a lightweight comparison script if needed

- [ ] **Step 1: Compute summary metrics for all three cases**

Compare:

- baseline `40 x 15`
- experiment `40 x 8`
- experiment `24 x 8`

Metrics must include:

- observation-space `post RMSE`
- observation-space `post corr`
- monthly lat-lon flux `post RMSE`
- monthly lat-lon flux `post corr`
- `post mean_abs / true mean_abs`
- approximate observation-to-state ratio
- `J_posterior mean`

- [ ] **Step 2: Check the decision rules**

Interpret results using the spec:

- does `40 x 8` improve monthly flux relative to `40 x 15`?
- does `24 x 8` improve monthly flux further?
- does either run move monthly posterior RMSE below the prior monthly RMSE?

- [ ] **Step 3: Save the summary artifact**

Write the comparison result to:

- `results/redesigned_osse_state_dim_comparison.json`


### Task 6: Document The Outcome

**Files:**
- Update: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Add a short results section**

Document:

- the experiment matrix
- the key metrics for each state dimension
- the interpretation of whether time freedom or total state size is the dominant issue

- [ ] **Step 2: Commit**

```bash
git add -- docs/4denvar_optimization_results.md results/redesigned_osse_state_dim_comparison.json
git commit -m "docs: summarize redesigned OSSE state-dimension experiments"
```


### Task 7: Final Verification

**Files:**
- Verify all changed config and result-summary artifacts

- [ ] **Step 1: Re-run any helper tests added during implementation**

If any helper script or comparison logic was added, run its targeted pytest coverage.

- [ ] **Step 2: Reconfirm the experiment outputs**

Check that all three result sets exist and the summary JSON is consistent with them.

- [ ] **Step 3: Record the key conclusion**

End with one explicit answer:

- whether reducing time/state freedom improves monthly flux recovery enough to justify further state-dimension redesign before touching `B/R` or operator logic again
