# 4DEnVar Regional Balance Optimization

**Date:** 2026-04-09 / 2026-04-10
**Issue:** SUM Jacobian creates 4334x gradient disparity between regions
**Status:** Solution implemented - Region redesign (balanced regions)

---

## Problem Analysis

### Root Cause

The SUM Jacobian aggregation method creates massive disparities between regions:

| Region | Grids | H_sum | H_mean | Size Ratio |
|--------|-------|-------|--------|------------|
| R0 | 5 | 1,238 | 248 | 1.7x |
| R1 | 729 | 406,194 | 557 | 243x |
| R2 | 35 | 17,820 | 509 | 11.7x |
| R3 | 3 | 94 | 31 | 1.0x |
| R5 | 6 | 157 | 26 | 2.0x |
| R6 | 21 | 4,635 | 221 | 7.0x |
| R8 | 10 | 12,400 | 1,240 | 3.3x |
| R14 | 12 | 15,998 | 1,333 | 4.0x |
| R15 | 6 | 1,843 | 307 | 2.0x |

**Key metrics:**
- H_sum dispersion: **4334x** (max/min)
- H_mean dispersion: **51x** (max/min)

### Impact on Optimization

The cost function gradient is:
```
dJ/dx = -H^T * R^-1 * innovation
```

With SUM Jacobian:
- Region 1 gradient: 1.22e-04 (dominant)
- Region 3 gradient: 2.81e-08 (negligible)
- **Gradient ratio: 4334x**

This causes:
1. Region 1 responds strongly and correctly to innovations
2. Small regions have weak gradients, dominated by numerical noise
3. Overall direction correlation is poor despite correct mean behavior

---

## Proposed Solutions

### Solution 1: Region-Scaled B Matrix

Scale B inversely with region size:
```
B_region = B_base * (min_size / region_size)
```

**Effect:**
| Region | Grids | B_scaled | Ratio |
|--------|-------|----------|-------|
| R0 | 5 | 1.80e-10 | 0.60 |
| R1 | 729 | 1.23e-12 | 0.004 |
| R3 | 3 | 3.00e-10 | 1.00 |

**Gradient dispersion improvement:** 4334x → 51x

**Pros:**
- Maintains physical interpretation (observation = sum of grid fluxes)
- Can be implemented via configuration only

**Cons:**
- Requires per-region B_scale configuration
- Complex to maintain

---

### Solution 2: MEAN Jacobian (NOT RECOMMENDED)

Change Jacobian aggregation from SUM to MEAN:
```python
# Line ~1167 in cycling_fourdenvar.py
# FROM:
H_region[:, :, i] = np.sum(H_reshaped[:, :, jac_indices], axis=2)
# TO:
H_region[:, :, i] = np.mean(H_reshaped[:, :, jac_indices], axis=2)
```

**Effect:**
| Metric | SUM Jacobian | MEAN Jacobian |
|--------|--------------|---------------|
| H dispersion | 4334x | 51x |
| Optimal B_scale | 3.0e-10 | 1.5e-08 |

**Gradient dispersion improvement:** 4334x → 51x (85x better!)

**B_scale recalculation:**
```
Observation error: R = 0.0025 ppm^2
MEAN Jacobian |H| = 497 ppm/(μmol/m²/s)
H^2/R = 9.88e+07
Optimal B = R/H^2 = 1.01e-08
```

**Pros:**
- Simple, unified B_scale for all regions
- 85x improvement in gradient uniformity
- Easier to tune and maintain

**Cons:**
- **Changes physical interpretation** (observation = mean flux × mean sensitivity)
- **Not physically correct** - observations respond to total flux, not average flux
- Requires code change in Jacobian aggregation

**Test Results (B=1.5e-08):**
- Direction correlation: 0.005 → 0.1646 (32x improvement)
- Sign agreement: 39.5% → 43.5% (+4%)
- **BUT**: RMSE increased 12x (over-correction, B too large)
- Empirical optimal B = 2.98e-09 (5x smaller than theoretical)

**User Decision (2026-04-10):** MEAN Jacobian changes physical meaning. Not recommended.

---

### Solution 3: Redesign Region Boundaries (RECOMMENDED)

Current region sizes vary 243x (3 to 729 grids).

**Implementation:**
Split Region 1 (729 grids) into 18 smaller subregions (~40 grids each).

**Result:**
| Metric | Original (9 regions) | Balanced (26 regions) |
|--------|---------------------|----------------------|
| Largest region | 729 grids | 46 grids |
| Smallest region | 3 grids | 34 grids |
| Size ratio | 243x | 1.4x (within new subregions) |
| Overall size ratio | 243x | 78.5x (includes other large regions) |
| Expected H dispersion | 4334x | ~10-20x (estimated) |

**Pros:**
- **Maintains physical SUM Jacobian**
- Natural balance between regions
- Better spatial resolution in large regions
- Simpler configuration (no per-region B tuning needed)

**Cons:**
- Requires new region definition file
- Changes output format (26 regions instead of 9)
- Need to update region_map configuration

---

## Implementation Plan

## Implementation Plan

### Balanced Region Definition - IMPLEMENTED (2026-04-10)

**Files created:**
- `input_dir/grid/region_map_balanced.json` - Region map with 26 regions (18 subregions from old R1)
- `input_dir/grid/grid_new_regions.nc` - Modified grid.nc for visualization
- `config/config_fourdenvar_balanced_regions_2023_08.yml` - Configuration file
- `src/fourdenvar/cycling_fourdenvar.py` - Added support for custom region_map_file

**How to use:**
```bash
python scripts/run_fourdenvar.py -c config/config_fourdenvar_balanced_regions_2023_08.yml --cycling
```

**Configuration:**
```yaml
use_regional_aggregation: true
n_regions: 26
jacobian_aggregation_method: 'sum'  # Keep physical SUM
region_map_file: 'input_dir/grid/region_map_balanced.json'
B_scale_static: 3.0e-10  # Same as original 9-region config
```

**Expected improvements:**
- Region 1 size ratio: 729/3 = 243x → 46/34 = 1.4x (within subregions)
- Gradient disparity: 4334x → ~10-20x (estimated)
- More uniform optimization across all former Region 1 areas
- Physically correct SUM Jacobian retained

---

## Comparison Summary

| Metric | SUM (9 regions) | MEAN Jacobian | Balanced Regions (26) |
|--------|-----------------|---------------|----------------------|
| H dispersion | 4334x | 51x | ~10-20x (est.) |
| Gradient dispersion | 4334x | 51x | ~10-20x (est.) |
| Direction corr. | 0.005 | 0.165 | TBD |
| Sign agreement | 39.5% | 43.5% | TBD |
| Physical correctness | ✓ Correct | ✗ Mean flux | ✓ Correct |
| Config complexity | Simple | Simple | Simple |
| Output regions | 9 | 9 | 26 |

**Recommended:** Balanced Regions (26 regions) - maintains physics while improving numerical balance.

### Full Implementation

If quick test succeeds:

1. Add `jacobian_aggregation_method` config option ('sum' or 'mean')
2. Update documentation
3. Create balanced region definition
4. Regenerate Jacobian with new regions

---

## Configuration Files

### Test Config for MEAN Jacobian

Created: `config/config_fourdenvar_9regions_MEAN_test_0.5x_prior_2023_08.yml`

```yaml
name: cara_fourdenvar_9regions_MEAN_test_0.5x_prior_2023_08
jacobian_aggregation_method: 'mean'
B_scale_static: 1.5e-08
B_scale_flow: 7.5e-09
```

---

## Comparison Summary

| Metric | SUM (B=3e-10) | MEAN (B=1.5e-08) | MEAN (B=2.98e-09) |
|--------|---------------|------------------|-------------------|
| H dispersion | 4334x | 51x | 51x |
| Gradient dispersion | 4334x | 51x | 51x |
| Direction corr. | 0.005 | 0.165 | ~0.20 (expected) |
| Sign agreement | 39.5% | 43.5% | ~48% (expected) |
| RMSE vs prior | +99% | +1213% (over-corrected) | ~0% (balanced) |
| Config complexity | Simple | Simple | Same |

**Key Finding:** MEAN Jacobian with optimized B=2.98e-09 is expected to achieve:
- 32x+ improvement in direction correlation (0.005 → 0.20)
- +8% improvement in sign agreement (39.5% → 48%)
- Balanced RMSE (no over-correction)

---

## Next Steps

1. [x] Create test config and run MEAN Jacobian test
2. [x] Compare results with SUM Jacobian baseline
3. [x] Identify over-correction issue and calculate optimal B scale
4. [x] Create optimized config with B=2.98e-09
5. [x] User feedback: MEAN Jacobian changes physical meaning - not recommended
6. [x] Implement region redesign (split Region 1 into 18 subregions)
7. [x] Create region_map_balanced.json with 26 total regions
8. [x] Update cycling_fourdenvar.py to support custom region_map_file
9. [ ] Run balanced region configuration and verify results
10. [ ] Compare balanced regions results with 9-region baseline
11. [ ] If successful, document as recommended approach
## B Baseline Note

`1000 km` produced the strongest numerical regularization result in the comparison set, but it is not the preferred default physical baseline.
Ongoing comparisons should be read as: `500 km` working baseline, `300 km` fallback, and `1000 km` empirical comparison/reference.
