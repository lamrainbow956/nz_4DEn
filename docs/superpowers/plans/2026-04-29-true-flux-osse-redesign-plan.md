# True Flux OSSE Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current scalar-multiple synthetic truth with a regionally and spatially perturbed truth, regenerate synthetic observations from hourly-native response, and rerun hourly-native FourDEnVar against that improved OSSE target.

**Architecture:** The new truth generator will operate on the prior flux field plus a stable region map, emit a new `true_flux` file, regenerate `dat_X` using the hourly-native response path, and then reuse the existing hourly-native FourDEnVar runtime chain for evaluation.

**Tech Stack:** Python, xarray, NumPy, existing regional aggregation utilities, hourly-native response scripts, pytest, existing FourDEnVar runtime.

---

### Task 1: Add A Truth Generator With Region-Scale And Local-Pattern Perturbations

**Files:**
- Add: `scripts/generate_true_flux_osse_v2.py`
- Test: `tests/test_scripts/test_generate_true_flux_osse_v2.py`

- [ ] **Step 1: Write the failing tests**

Cover the core truth-design invariants:

- output truth shape matches input prior
- truth is not representable as a single scalar multiple of prior
- perturbations remain bounded
- region-scale application is reproducible from a fixed seed or explicit parameters

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest tests/test_scripts/test_generate_true_flux_osse_v2.py -q
```

- [ ] **Step 3: Implement the generator**

The script should:

- read the prior flux file
- read the region map used by the target experiment
- apply region-level scale factors
- apply a bounded within-region local pattern
- write a new `true_flux` file under a distinct OSSE-v2 name

The first version should keep the original temporal evolution unchanged.

- [ ] **Step 4: Run tests to verify they pass**

Run the same pytest command and confirm pass.

- [ ] **Step 5: Commit**

```bash
git add -- scripts/generate_true_flux_osse_v2.py tests/test_scripts/test_generate_true_flux_osse_v2.py
git commit -m "feat: add redesigned OSSE truth generator"
```


### Task 2: Regenerate Synthetic Observations From Hourly-Native Response

**Files:**
- Modify or add: a script for rebuilding synthetic obs, preferably extending the current hourly-native regeneration path
- Test: targeted script test if needed

- [ ] **Step 1: Write or extend tests**

Ensure regenerated `dat_X`:

- uses the new truth file
- uses hourly-native response, not compressed Jacobian
- preserves expected observation dimensions and metadata

- [ ] **Step 2: Implement the regeneration path**

Preferred outcome:

- either extend `scripts/regenerate_synth_obs_hourly_native.py`
- or add a dedicated OSSE-v2 regeneration script

Outputs should include:

- a new synthetic observation file
- a clear artifact name that distinguishes it from the old scalar-truth synthetic obs

- [ ] **Step 3: Verify the regenerated observation file**

Check:

- file exists
- `dat_X` statistics differ materially from the old scalar-truth OSSE
- dimensions match the experiment expectations

- [ ] **Step 4: Commit**

```bash
git add -- <regeneration-script> <any-new-tests>
git commit -m "feat: regenerate OSSE observations from redesigned truth"
```


### Task 3: Add A New Experiment Config For The Redesigned OSSE

**Files:**
- Add: a new FourDEnVar config based on the active hourly-native priorcov run

- [ ] **Step 1: Create the new config**

Base it on:

- `config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml`

Change only what is needed:

- `name`
- `true_flux_path`
- synthetic observation source if configured explicitly by type/path
- any artifact labels needed to keep results separate from the old OSSE

- [ ] **Step 2: Sanity-check the config**

Verify:

- it contains no deprecated FourDEnVar runtime switches
- it points at the redesigned truth/obs products
- it still uses the active hourly-native main chain

- [ ] **Step 3: Commit**

```bash
git add -- <new-config-path>
git commit -m "config: add redesigned true-flux OSSE experiment"
```


### Task 4: Rerun Hourly-Native FourDEnVar Against The Redesigned OSSE

**Files:**
- Runtime outputs only

- [ ] **Step 1: Execute the redesigned OSSE run**

Run:

```bash
python src/run_inversion.py -c <new-config-path>
```

- [ ] **Step 2: Verify runtime success**

Confirm:

- exit code `0`
- all expected cycles complete
- post-process and plotting complete
- result directory is separate from the old scalar-truth OSSE


### Task 5: Compare Redesigned-OSSE Performance Against Prior

**Files:**
- Add or extend: comparison/report script if needed
- Update: `docs/4denvar_optimization_results.md`

- [ ] **Step 1: Compute evaluation metrics**

At minimum compare:

- observation-space prior vs posterior RMSE
- monthly lat-lon flux prior vs posterior RMSE
- regional or state-time diagnostics if helpful

- [ ] **Step 2: Interpret the result in the new OSSE context**

The key question is no longer global-scale recovery. The comparison should now assess:

- whether posterior improves recovery of nontrivial spatial differences from the prior

- [ ] **Step 3: Update docs**

Document:

- how the new truth differs from the old scalar-truth setup
- what changed in the resulting evaluation
- whether hourly-native FourDEnVar still outperforms the prior under this stronger OSSE

- [ ] **Step 4: Commit**

```bash
git add -- docs/4denvar_optimization_results.md <comparison-script-if-any>
git commit -m "docs: summarize redesigned OSSE evaluation"
```


### Task 6: Final Verification

**Files:**
- All changed files above

- [ ] **Step 1: Run targeted tests**

Expected verification set:

```bash
$env:PYTHONPATH='E:\CARBON-NZ\src'; python -m pytest tests/test_scripts/test_generate_true_flux_osse_v2.py -q
```

plus any synthetic-observation regeneration tests added in Task 2.

- [ ] **Step 2: Verify the real experiment artifacts**

Confirm:

- redesigned truth file exists
- redesigned synthetic obs exists
- redesigned hourly-native result directory exists
- result metrics can be reproduced from saved artifacts

- [ ] **Step 3: Final review**

Before calling the redesign complete, verify:

- the new truth is not a scalar multiple of the prior
- the new synthetic observations truly come from hourly-native response
- the new evaluation is answering a stronger OSSE question than before

---

## Recommended Execution Order

1. Task 1: truth generator
2. Task 2: synthetic observation regeneration
3. Task 3: new config
4. Task 4: real redesigned-OSSE rerun
5. Task 5: evaluation and documentation
6. Task 6: final verification

## Expected Outcome

After this plan:

- the OSSE truth will no longer share exact spatial shape with the prior
- synthetic observations will remain source-consistent with hourly-native response
- hourly-native FourDEnVar can be evaluated on a spatially meaningful benchmark rather than a scalar-amplitude shortcut
