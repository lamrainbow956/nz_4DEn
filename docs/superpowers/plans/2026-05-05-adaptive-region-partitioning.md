# Adaptive Region Partitioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a real-assimilation-oriented tool that creates full-coverage adaptive region maps from footprint/prior information without freezing low-sensitivity areas.

**Architecture:** Implement a focused script, `scripts/build_adaptive_region_map.py`, with testable pure functions for score normalization, weight handling, fine/coarse partitioning, spatial grouping, region-map construction, and output writing. The CLI will be thin and will call these functions after resolving inputs from an existing FourDEnVar config.

**Tech Stack:** Python, NumPy, pandas, xarray, PyYAML, pytest, existing CARBON-NZ config and custom region-map JSON conventions.

---

## File Structure

- Create `scripts/build_adaptive_region_map.py`: CLI plus pure functions for scoring, grouping, map construction, and output writing.
- Create `tests/test_scripts/test_build_adaptive_region_map.py`: synthetic unit tests for score handling, full coverage, grouping, schema, and OSSE-input guardrails.
- Optionally modify no production assimilation code in this first implementation.

## Task 1: Score Normalization and Weight Resolution

**Files:**
- Create: `scripts/build_adaptive_region_map.py`
- Test: `tests/test_scripts/test_build_adaptive_region_map.py`

- [ ] **Step 1: Write failing tests for normalization and weight redistribution**

Add this to `tests/test_scripts/test_build_adaptive_region_map.py`:

```python
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from build_adaptive_region_map import normalize_metric, resolve_effective_weights, compute_region_scores


def test_normalize_metric_handles_constant_values():
    values = np.array([5.0, 5.0, 5.0])

    normalized = normalize_metric(values)

    assert np.allclose(normalized, np.zeros(3))


def test_resolve_effective_weights_redistributes_missing_terms():
    weights = {
        "sensitivity": 0.45,
        "prior_flux": 0.25,
        "prior_variability": 0.15,
        "prior_uncertainty": 0.10,
        "coverage": 0.05,
    }

    effective = resolve_effective_weights(weights, available_terms=["sensitivity", "prior_flux"])

    assert set(effective) == {"sensitivity", "prior_flux"}
    assert effective["sensitivity"] == pytest.approx(0.45 / 0.70)
    assert effective["prior_flux"] == pytest.approx(0.25 / 0.70)
    assert sum(effective.values()) == pytest.approx(1.0)


def test_compute_region_scores_combines_available_metrics():
    metrics = {
        "sensitivity": np.array([0.0, 10.0, 5.0]),
        "prior_flux": np.array([1.0, 1.0, 9.0]),
    }
    weights = {"sensitivity": 0.75, "prior_flux": 0.25}

    scores, effective_weights = compute_region_scores(metrics, weights)

    assert effective_weights == weights
    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 1
    assert scores[1] > scores[2] > scores[0]
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: import failure because `build_adaptive_region_map.py` does not exist.

- [ ] **Step 3: Implement score helpers**

Create `scripts/build_adaptive_region_map.py` with:

```python
"""Build adaptive full-coverage region maps for assimilation experiments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


DEFAULT_WEIGHTS = {
    "sensitivity": 0.45,
    "prior_flux": 0.25,
    "prior_variability": 0.15,
    "prior_uncertainty": 0.10,
    "coverage": 0.05,
}


def normalize_metric(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros_like(arr, dtype=float)
    clean = np.where(finite, arr, np.nan)
    min_value = float(np.nanmin(clean))
    max_value = float(np.nanmax(clean))
    if np.isclose(max_value, min_value):
        return np.zeros_like(arr, dtype=float)
    normalized = (clean - min_value) / (max_value - min_value)
    return np.where(np.isfinite(normalized), normalized, 0.0)


def resolve_effective_weights(
    weights: Mapping[str, float],
    available_terms: Iterable[str],
) -> Dict[str, float]:
    available = [term for term in available_terms if term in weights and float(weights[term]) > 0]
    total = sum(float(weights[term]) for term in available)
    if total <= 0:
        raise ValueError("At least one available metric must have a positive weight")
    return {term: float(weights[term]) / total for term in available}


def compute_region_scores(
    metrics: Mapping[str, Sequence[float]],
    weights: Mapping[str, float] | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    available_terms = [term for term, values in metrics.items() if values is not None]
    effective_weights = resolve_effective_weights(weights, available_terms)
    n_regions = len(np.asarray(metrics[available_terms[0]], dtype=float).reshape(-1))
    scores = np.zeros(n_regions, dtype=float)
    for term, weight in effective_weights.items():
        values = np.asarray(metrics[term], dtype=float).reshape(-1)
        if len(values) != n_regions:
            raise ValueError(f"Metric {term} length {len(values)} does not match {n_regions}")
        scores += weight * normalize_metric(values)
    return scores, effective_weights
```

- [ ] **Step 4: Run tests and verify Task 1 passes**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit Task 1**

Run:

```powershell
git add -- scripts/build_adaptive_region_map.py tests/test_scripts/test_build_adaptive_region_map.py
git commit -m "feat: add adaptive region scoring helpers"
```

## Task 2: Fine Region Selection and Full-Coverage Coarse Grouping

**Files:**
- Modify: `scripts/build_adaptive_region_map.py`
- Modify: `tests/test_scripts/test_build_adaptive_region_map.py`

- [ ] **Step 1: Add tests for deterministic partitioning and full coverage**

Append:

```python
from build_adaptive_region_map import build_adaptive_groups, build_region_map_payload


def test_build_adaptive_groups_keeps_top_regions_fine_and_covers_all():
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    native_regions = [10, 11, 12, 13, 14, 15]

    groups = build_adaptive_groups(
        native_regions=native_regions,
        scores=scores,
        fine_regions=2,
        coarse_regions=2,
    )

    assert groups[0] == [10]
    assert groups[1] == [12]
    covered = sorted(member for members in groups.values() for member in members)
    assert covered == native_regions
    assert len(groups) == 4


def test_build_region_map_payload_uses_native_region_index_space():
    groups = {0: [10], 1: [12], 2: [11, 13], 3: [14, 15]}

    payload = build_region_map_payload(groups, source_grid_file="grid3_prior_coverage.nc")

    assert payload["n_regions"] == 4
    assert payload["index_space"] == "native_region"
    assert payload["source_grid_file"] == "grid3_prior_coverage.nc"
    assert payload["native_regions"] == [10, 11, 12, 13, 14, 15]
    assert payload["region_map"]["2"] == [11, 13]
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: import failure for `build_adaptive_groups`.

- [ ] **Step 3: Implement grouping and payload helpers**

Append to `scripts/build_adaptive_region_map.py`:

```python
def _validate_partition_inputs(native_regions: Sequence[int], scores: Sequence[float]) -> Tuple[List[int], np.ndarray]:
    native = [int(region) for region in native_regions]
    score_arr = np.asarray(scores, dtype=float).reshape(-1)
    if len(native) != len(score_arr):
        raise ValueError(f"native region count {len(native)} does not match score count {len(score_arr)}")
    if len(set(native)) != len(native):
        raise ValueError("native_regions contains duplicates")
    return native, score_arr


def build_adaptive_groups(
    native_regions: Sequence[int],
    scores: Sequence[float],
    fine_regions: int,
    coarse_regions: int,
) -> Dict[int, List[int]]:
    native, score_arr = _validate_partition_inputs(native_regions, scores)
    if fine_regions < 0 or coarse_regions < 1:
        raise ValueError("fine_regions must be >= 0 and coarse_regions must be >= 1")
    if fine_regions >= len(native):
        raise ValueError("fine_regions must be smaller than the number of native regions")

    ordered_indices = sorted(range(len(native)), key=lambda idx: (-score_arr[idx], native[idx]))
    fine_indices = set(ordered_indices[: int(fine_regions)])
    groups: Dict[int, List[int]] = {}
    next_group = 0
    for idx in ordered_indices[: int(fine_regions)]:
        groups[next_group] = [native[idx]]
        next_group += 1

    coarse_members = [native[idx] for idx in range(len(native)) if idx not in fine_indices]
    coarse_members = sorted(coarse_members)
    buckets = [[] for _ in range(int(coarse_regions))]
    for offset, region in enumerate(coarse_members):
        buckets[offset % int(coarse_regions)].append(region)
    for bucket in buckets:
        if bucket:
            groups[next_group] = bucket
            next_group += 1
    return groups


def build_region_map_payload(groups: Mapping[int, Sequence[int]], source_grid_file: str) -> dict:
    normalized_groups = {
        int(group_id): sorted(int(member) for member in members)
        for group_id, members in groups.items()
    }
    all_members = [member for members in normalized_groups.values() for member in members]
    if len(all_members) != len(set(all_members)):
        raise ValueError("region groups contain duplicate native regions")
    return {
        "n_regions": len(normalized_groups),
        "index_space": "native_region",
        "source_grid_file": source_grid_file,
        "native_regions": sorted(all_members),
        "region_map": {str(group_id): normalized_groups[group_id] for group_id in sorted(normalized_groups)},
    }
```

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: all current tests pass.

- [ ] **Step 5: Commit Task 2**

Run:

```powershell
git add -- scripts/build_adaptive_region_map.py tests/test_scripts/test_build_adaptive_region_map.py
git commit -m "feat: build full-coverage adaptive region groups"
```

## Task 3: Input Guards and Synthetic Metric Loading

**Files:**
- Modify: `scripts/build_adaptive_region_map.py`
- Modify: `tests/test_scripts/test_build_adaptive_region_map.py`

- [ ] **Step 1: Add tests for assimilation-mode OSSE guard and CSV metric loading**

Append:

```python
from build_adaptive_region_map import load_metric_table, validate_mode_inputs


def test_validate_mode_inputs_rejects_true_flux_in_assimilation_mode():
    with pytest.raises(ValueError, match="true flux"):
        validate_mode_inputs(mode="assimilation", true_flux_path="true_flux.nc")


def test_load_metric_table_reads_region_metrics(tmp_path):
    metric_path = tmp_path / "metrics.csv"
    metric_path.write_text(
        "native_region,sensitivity,prior_flux,prior_variability\n"
        "10,1.0,5.0,0.5\n"
        "11,2.0,4.0,0.2\n",
        encoding="utf-8",
    )

    native_regions, metrics = load_metric_table(metric_path)

    assert native_regions == [10, 11]
    assert np.allclose(metrics["sensitivity"], [1.0, 2.0])
    assert np.allclose(metrics["prior_flux"], [5.0, 4.0])
    assert np.allclose(metrics["prior_variability"], [0.5, 0.2])
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: import failure for `load_metric_table`.

- [ ] **Step 3: Implement guard and metric CSV loader**

Append:

```python
def validate_mode_inputs(mode: str, true_flux_path: str | None = None) -> None:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"assimilation", "osse-eval"}:
        raise ValueError("mode must be either 'assimilation' or 'osse-eval'")
    if normalized_mode == "assimilation" and true_flux_path:
        raise ValueError("true flux inputs are only allowed in osse-eval mode")


def load_metric_table(path: str | Path) -> Tuple[List[int], Dict[str, np.ndarray]]:
    metric_path = Path(path)
    with metric_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Metric table is empty: {metric_path}")
    if "native_region" not in rows[0]:
        raise ValueError("Metric table must contain a native_region column")

    native_regions = [int(row["native_region"]) for row in rows]
    metrics: Dict[str, np.ndarray] = {}
    for column in rows[0]:
        if column == "native_region":
            continue
        metrics[column] = np.array([float(row[column]) for row in rows], dtype=float)
    return native_regions, metrics
```

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit Task 3**

Run:

```powershell
git add -- scripts/build_adaptive_region_map.py tests/test_scripts/test_build_adaptive_region_map.py
git commit -m "feat: load adaptive region design metrics"
```

## Task 4: Output Writing and CLI

**Files:**
- Modify: `scripts/build_adaptive_region_map.py`
- Modify: `tests/test_scripts/test_build_adaptive_region_map.py`

- [ ] **Step 1: Add test for writing output files**

Append:

```python
from build_adaptive_region_map import write_region_design_outputs


def test_write_region_design_outputs_creates_map_scores_and_summary(tmp_path):
    groups = {0: [10], 1: [11, 12]}
    scores = np.array([0.9, 0.2, 0.1])
    metrics = {"sensitivity": np.array([10.0, 2.0, 1.0])}
    effective_weights = {"sensitivity": 1.0}

    created = write_region_design_outputs(
        output_root=tmp_path,
        grid_dir=tmp_path / "grid",
        tag="unit",
        source_grid_file="grid3_prior_coverage.nc",
        native_regions=[10, 11, 12],
        groups=groups,
        scores=scores,
        metrics=metrics,
        effective_weights=effective_weights,
        mode="assimilation",
    )

    assert Path(created["region_map"]).exists()
    assert Path(created["scores"]).exists()
    assert Path(created["groups"]).exists()
    assert Path(created["summary"]).exists()
    summary = json.loads(Path(created["summary"]).read_text(encoding="utf-8"))
    assert summary["mode"] == "assimilation"
    assert summary["n_regions"] == 2
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: import failure for `write_region_design_outputs`.

- [ ] **Step 3: Implement output writing**

Append:

```python
def write_region_design_outputs(
    output_root: str | Path,
    grid_dir: str | Path,
    tag: str,
    source_grid_file: str,
    native_regions: Sequence[int],
    groups: Mapping[int, Sequence[int]],
    scores: Sequence[float],
    metrics: Mapping[str, Sequence[float]],
    effective_weights: Mapping[str, float],
    mode: str,
) -> Dict[str, str]:
    output_dir = Path(output_root) / "region_design" / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_dir = Path(grid_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)

    region_map_path = grid_dir / f"region_map_grid3_adaptive_{tag}.json"
    scores_path = output_dir / "region_scores.csv"
    groups_path = output_dir / "region_groups.csv"
    summary_path = output_dir / "region_design_summary.json"

    payload = build_region_map_payload(groups, source_grid_file=source_grid_file)
    region_map_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    score_arr = np.asarray(scores, dtype=float).reshape(-1)
    metric_arrays = {name: np.asarray(values, dtype=float).reshape(-1) for name, values in metrics.items()}
    with scores_path.open("w", encoding="utf-8", newline="") as f:
        columns = ["native_region", "score"] + sorted(metric_arrays)
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for idx, native_region in enumerate(native_regions):
            row = {"native_region": int(native_region), "score": float(score_arr[idx])}
            for name in sorted(metric_arrays):
                row[name] = float(metric_arrays[name][idx])
            writer.writerow(row)

    with groups_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["state_region", "native_regions", "n_native_regions"])
        writer.writeheader()
        for state_region in sorted(groups):
            members = [int(member) for member in groups[state_region]]
            writer.writerow(
                {
                    "state_region": int(state_region),
                    "native_regions": " ".join(str(member) for member in members),
                    "n_native_regions": len(members),
                }
            )

    summary = {
        "mode": mode,
        "tag": tag,
        "n_regions": len(groups),
        "n_native_regions": len(native_regions),
        "effective_weights": dict(effective_weights),
        "region_map": str(region_map_path),
        "scores": str(scores_path),
        "groups": str(groups_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "region_map": str(region_map_path),
        "scores": str(scores_path),
        "groups": str(groups_path),
        "summary": str(summary_path),
    }
```

- [ ] **Step 4: Implement CLI**

Append:

```python
def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_from_metric_table(args: argparse.Namespace) -> Dict[str, str]:
    validate_mode_inputs(args.mode, args.true_flux_path)
    config = load_config(args.config)
    native_regions, metrics = load_metric_table(args.metrics)
    scores, effective_weights = compute_region_scores(metrics, DEFAULT_WEIGHTS)
    groups = build_adaptive_groups(
        native_regions=native_regions,
        scores=scores,
        fine_regions=args.fine_regions,
        coarse_regions=args.coarse_regions,
    )
    workflow_dir = Path(str(config.get("workflow_dir", REPO_ROOT))).resolve()
    output_root = Path(str(config.get("output_dir", workflow_dir / "results"))).resolve()
    grid_dir = workflow_dir / "input_dir" / "grid"
    source_grid_file = str(config.get("prior_flux_grid_file", config.get("grid_file", "grid3_prior_coverage.nc")))
    return write_region_design_outputs(
        output_root=output_root,
        grid_dir=grid_dir,
        tag=args.tag,
        source_grid_file=source_grid_file,
        native_regions=native_regions,
        groups=groups,
        scores=scores,
        metrics=metrics,
        effective_weights=effective_weights,
        mode=args.mode,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--metrics", required=True, help="CSV with native_region and metric columns")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--fine-regions", type=int, default=20)
    parser.add_argument("--coarse-regions", type=int, default=8)
    parser.add_argument("--mode", choices=["assimilation", "osse-eval"], default="assimilation")
    parser.add_argument("--true-flux-path")
    args = parser.parse_args()
    created = build_from_metric_table(args)
    print(json.dumps(created, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit Task 4**

Run:

```powershell
git add -- scripts/build_adaptive_region_map.py tests/test_scripts/test_build_adaptive_region_map.py
git commit -m "feat: write adaptive region map outputs"
```

## Task 5: Generate a Current Baseline Adaptive Map from Existing Ranking Metrics

**Files:**
- Create: `results/region_design/grid3_adaptive_f20_c8_candidate_metrics.csv` only if committing results is explicitly requested later.
- No code changes expected.

- [ ] **Step 1: Create a temporary metric table from existing active-region ranking**

Run this in the worktree:

```powershell
@'
import json
from pathlib import Path

ranking = json.loads(Path("results/active_region_ranking/active_region_ranking.json").read_text(encoding="utf-8"))["ranking"]
out = Path("results/region_design/grid3_adaptive_f20_c8_candidate_metrics.csv")
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as f:
    f.write("native_region,sensitivity,prior_flux,prior_variability\n")
    for item in ranking:
        region = int(item["region"])
        sensitivity = float(item["sensitivity_norm"])
        proxy_flux = float(item["truth_gap_norm"])
        f.write(f"{region},{sensitivity},{proxy_flux},0.0\n")
print(out)
'@ | python -
```

Expected: prints a metrics CSV path. This is a temporary OSSE-derived proxy and must be labelled as diagnostic, not as the final real-assimilation metric source.

- [ ] **Step 2: Run CLI in `osse-eval` mode for the proxy candidate**

Run:

```powershell
python scripts/build_adaptive_region_map.py `
  --config config/experiments/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_physB_s050_bscale_x200_b4_priorcov_redesigned_osse.yml `
  --metrics results/region_design/grid3_adaptive_f20_c8_candidate_metrics.csv `
  --tag grid3_adaptive_f20_c8_candidate `
  --fine-regions 20 `
  --coarse-regions 8 `
  --mode osse-eval `
  --true-flux-path E:/CARBON-NZ/input_dir/priors/priors/land/Biome_CenW/true_flux_osse_v2.nc
```

Expected: writes a region map under `E:/CARBON-NZ/input_dir/grid/` and diagnostics under `E:/CARBON-NZ/results/region_design/grid3_adaptive_f20_c8_candidate/`.

- [ ] **Step 3: Inspect summary**

Run:

```powershell
Get-Content E:/CARBON-NZ/results/region_design/grid3_adaptive_f20_c8_candidate/region_design_summary.json
```

Expected: `n_regions` is about 28, `mode` is `osse-eval`, all native regions from the metric table are represented once.

- [ ] **Step 4: Do not commit generated result files by default**

Generated `results/` and `input_dir/` outputs are ignored by default. Only commit a candidate region map later if the user explicitly selects it as an experiment input.

## Task 6: Final Verification and Documentation Note

**Files:**
- Modify: `docs/superpowers/specs/2026-05-05-adaptive-region-partitioning-design.md` only if implementation reveals a necessary design clarification.

- [ ] **Step 1: Run focused tests**

Run:

```powershell
python -m pytest tests/test_scripts/test_build_adaptive_region_map.py tests/test_scripts/test_rank_active_regions.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Run diff check**

Run:

```powershell
git diff --check
```

Expected: no whitespace errors.

- [ ] **Step 3: Review git status**

Run:

```powershell
git status --short
```

Expected: only intentional source/test/doc files are modified or staged; ignored result files may exist but should not be staged.

- [ ] **Step 4: Final commit if needed**

If Task 6 introduced doc clarifications, commit them:

```powershell
git add -- docs/superpowers/specs/2026-05-05-adaptive-region-partitioning-design.md
git commit -m "docs: clarify adaptive region implementation"
```

If no files changed, skip this commit.

## Self-Review

Spec coverage:

- Real-assimilation default mode is covered by `validate_mode_inputs` and CLI default.
- OSSE-only true flux is rejected in `assimilation` mode and allowed only as an explicit CLI argument in `osse-eval`.
- Full coverage is covered by grouping and payload tests.
- Scoring uses only available metrics and redistributes weights when optional metrics are missing.
- Output schema follows the existing custom `region_map` convention.

Known limitation of the first implementation:

- The first grouping implementation uses deterministic round-robin coarse grouping, not true spatial connectivity. This is acceptable only as a first working vertical slice. The next refinement should replace it with centroid/adjacency-aware grouping before production use.
