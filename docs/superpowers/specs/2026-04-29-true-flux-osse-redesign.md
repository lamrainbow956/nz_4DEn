# True Flux OSSE Redesign

## Goal

Replace the current synthetic-truth setup, where `true_flux` is only a global scalar multiple of `prior_flux`, with a more informative OSSE truth that differs from the prior in both regional amplitude and intra-region spatial structure.

## Problem

The current setup effectively defines:

- `true_flux = 2.0 * prior_flux`

This means:

- prior and truth share exactly the same spatial pattern
- monthly spatial RMSE strongly favors the prior even when the posterior fits observations much better
- the experiment tests amplitude recovery more than spatial-structure recovery

That makes it a poor benchmark for evaluating whether the new hourly-native FourDEnVar path can recover realistic flux structure.

## Target Truth Design

The new synthetic truth should be constructed from three factors:

1. `prior_flux`
2. a region-level scale field `region_scale_r`
3. a region-internal spatial perturbation field `local_pattern`

Conceptually:

`true_flux = prior_flux * region_scale_r * local_pattern`

Constraints:

- `region_scale_r` varies by region, not globally
- `local_pattern` is spatially smooth and bounded
- truth remains physically plausible and close enough to the prior for inversion to remain meaningful
- time structure should initially remain unchanged; this redesign focuses on spatial realism first

## Recommended First Version

For the first redesigned truth:

- choose region scales in a moderate range such as `0.7` to `1.4`
- apply stronger perturbations only to a subset of regions
- define a bounded within-region perturbation field with amplitude around `+/-20%` to `+/-30%`
- keep temporal evolution inherited from the current prior

This produces a truth that is meaningfully different from the prior without becoming arbitrary.

## Deliverables

The redesign should produce:

- a new truth-generation script
- a new `true_flux` NetCDF product
- a regenerated synthetic observation file built from hourly-native response and the new truth
- a documented experiment label that distinguishes this redesigned OSSE from the old scalar-truth OSSE

## Evaluation Objective

The redesigned OSSE should make it possible to answer a better question:

- can hourly-native FourDEnVar recover nontrivial spatial flux differences from the prior?

rather than the weaker current question:

- can the system correct a global multiplicative bias?

## Acceptance Criteria

The redesign is acceptable when:

1. `true_flux` is no longer representable as a single scalar multiple of `prior_flux`
2. the new truth remains bounded and physically interpretable
3. regenerated synthetic observations are consistent with hourly-native response
4. subsequent hourly-native reruns can be compared against this new truth without the old spatial-pattern shortcut
