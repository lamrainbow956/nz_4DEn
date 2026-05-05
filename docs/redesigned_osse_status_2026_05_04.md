# Redesigned OSSE Status Summary

Date: 2026-05-04

This note summarizes the current redesigned OSSE testing status before starting the adaptive region-partitioning tool design.

## Confirmed Method and Code Issues

The earlier cases where posterior adjustments appeared to move in the opposite direction were mainly caused by diagnostic prior misalignment, not by a confirmed optimizer sign error. After switching the diagnostics to compare each cycle against the runtime prior, the negative cycles disappeared.

The previous B-matrix spatial structure also had a core issue: region coordinates were effectively pseudo-coordinates rather than physical centroids. This made spatial correlation lengths such as 200-500 km difficult to interpret physically. The current branch now uses physical region centroids for FourDEnVar B construction.

The dilution/Jacobian aggregation tests showed that spatial aggregation introduces relatively small error, while temporal aggregation can introduce large error. The main FourDEnVar chain has therefore been moved to the hourly native response path, avoiding the old temporally compressed Jacobian path.

## B-Structure Tests

After fixing physical B coordinates, the B spatial correlation length sweep showed:

| B length | Post RMSE | Flux cosine |
| --- | ---: | ---: |
| 50 km | 0.06248 | 0.1655 |
| 100 km | 0.06656 | 0.1666 |
| 200 km | 0.07272 | 0.1696 |
| 300 km | 0.07696 | 0.1722 |
| 500 km | 0.08365 | 0.1764 |

The 50 km case is preferred because it gives the best concentration fit and has stronger physical interpretability. The 500 km case has slightly higher flux cosine but lacks clear physical support for the current domain and observing setup.

At 50 km, the B-scale sweep showed:

| B scale | Post RMSE | Flux cosine |
| --- | ---: | ---: |
| 0.5x | 0.06699 | 0.1670 |
| 1x | 0.06248 | 0.1655 |
| 2x | 0.06186 | 0.1645 |
| 4x | 0.06020 | 0.1640 |

The 4x case gives the lowest concentration RMSE but is more likely to overfit. The current recommended robust B baseline is therefore 50 km with 2x B scale.

## Current Recommended Baseline

The current baseline for subsequent tests is:

```yaml
B_spatial_corr_len: 50.0
B_scale_static: 2.4e-07
B_scale_flow: 1.2e-07
flux_scale: 0.5
stations: [YC, HXW]
obs_hours: [0, 3, 6, 9, 12, 15, 18, 21]
window_length: 8
cycle_interval: 6
```

The full-state `s050 + B-scale 2x` result is:

| Case | Cycles | Post RMSE | Mean obs RMSE improvement | Flux cosine | Sign match | Bad cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full s050 x2 | 41 | 0.06186 | 5.382 | 0.1645 | 0.5227 | 0 |

This should remain the current numerical baseline for evaluating region-design changes.

## Active-Region Diagnostic Tests

The active-region tests were run with the same 50 km, 2x B-scale baseline, but with the state space restricted to the highest-information regions selected by a `Jacobian sensitivity x true-prior gap` score.

| Case | Cycles | Post RMSE | Mean obs RMSE improvement | Flux cosine | Sign match | Bad cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| active15 | 41 | 0.07645 | 5.549 | 0.1929 | 0.5962 | 2 |
| active20 | 41 | 0.06217 | 5.404 | 0.2030 | 0.5789 | 0 |
| active25 | 41 | 0.06191 | 5.388 | 0.1867 | 0.5540 | 0 |

The active20 result is useful diagnostically: reducing low-information degrees of freedom can improve flux-direction metrics without materially degrading concentration RMSE.

However, active20 is not a suitable long-term main design because regions outside the active set are fixed to prior and only handled through inactive-background subtraction. With only one month of data, this can wrongly freeze regions that may become observable in other months.

## Updated Direction

The next step should not be to keep dropping low-information regions from the state space. The better direction is an adaptive full-coverage region partition:

- High-information or high-flux-impact areas should remain fine or be split into subregions.
- Low-information areas should be merged into coarser background regions.
- Every prior-coverage region should remain adjustable, so future months with different footprints can still update currently weakly observed areas.

The next tool should help generate these adaptive region maps from dilution/footprints and prior flux information.
