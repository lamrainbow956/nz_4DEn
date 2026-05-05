from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from build_adaptive_region_map import (  # noqa: E402
    build_adaptive_groups,
    build_region_map_payload,
    compute_region_scores,
    load_metric_table,
    normalize_metric,
    resolve_effective_weights,
    validate_mode_inputs,
)


def test_normalize_metric_returns_zeros_for_constant_values():
    normalized = normalize_metric([5, 5, 5])

    np.testing.assert_allclose(normalized, np.zeros(3))


def test_validate_mode_inputs_rejects_true_flux_for_assimilation():
    with pytest.raises(ValueError, match="true flux"):
        validate_mode_inputs(mode="assimilation", true_flux_path="true_flux.nc")


@pytest.mark.parametrize("mode", ["Assimilation", " assimilation ", "OSSE-EVAL", " osse-eval "])
def test_validate_mode_inputs_normalizes_mode(mode):
    validate_mode_inputs(mode=mode)


@pytest.mark.parametrize("true_flux_path", ["", "   "])
def test_validate_mode_inputs_treats_empty_true_flux_path_as_absent(true_flux_path):
    validate_mode_inputs(mode="assimilation", true_flux_path=true_flux_path)


def test_load_metric_table_reads_native_regions_and_metrics(tmp_path):
    metric_path = tmp_path / "metrics.csv"
    metric_path.write_text(
        "native_region,sensitivity,prior_flux,prior_variability\n"
        "10,1.5,2.5,3.5\n"
        "11,4.5,5.5,6.5\n",
        encoding="utf-8",
    )

    native_regions, metrics = load_metric_table(metric_path)

    assert native_regions == [10, 11]
    assert set(metrics) == {"sensitivity", "prior_flux", "prior_variability"}
    np.testing.assert_allclose(metrics["sensitivity"], [1.5, 4.5])
    np.testing.assert_allclose(metrics["prior_flux"], [2.5, 5.5])
    np.testing.assert_allclose(metrics["prior_variability"], [3.5, 6.5])


def test_load_metric_table_rejects_missing_metric_values(tmp_path):
    metric_path = tmp_path / "metrics.csv"
    metric_path.write_text(
        "native_region,sensitivity,prior_flux\n"
        "10,1.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="prior_flux.*numeric"):
        load_metric_table(metric_path)


def test_resolve_effective_weights_redistributes_available_terms():
    effective_weights = resolve_effective_weights(
        {
            "sensitivity": 0.45,
            "prior_flux": 0.25,
            "prior_variability": 0.15,
            "prior_uncertainty": 0.10,
            "coverage": 0.05,
        },
        available_terms={"sensitivity", "prior_flux"},
    )

    assert effective_weights == {
        "sensitivity": 0.45 / 0.70,
        "prior_flux": 0.25 / 0.70,
    }


@pytest.mark.parametrize("bad_weight", [float("inf"), float("nan")])
def test_resolve_effective_weights_rejects_non_finite_available_weights(bad_weight):
    with pytest.raises(ValueError, match="non-finite weight"):
        resolve_effective_weights(
            {"sensitivity": bad_weight, "prior_flux": 0.25},
            available_terms={"sensitivity", "prior_flux"},
        )


def test_compute_region_scores_combines_available_metrics():
    metrics = {
        "sensitivity": [1.0, 3.0, 2.0],
        "prior_flux": [10.0, 0.0, 5.0],
        "prior_variability": None,
        "prior_uncertainty": None,
        "coverage": None,
    }

    scores, effective_weights = compute_region_scores(metrics)

    assert effective_weights == {
        "sensitivity": 0.45 / 0.70,
        "prior_flux": 0.25 / 0.70,
    }
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, [0.25 / 0.70, 0.45 / 0.70, 0.5])
    assert list(np.argsort(-scores)) == [1, 2, 0]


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


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_build_adaptive_groups_rejects_non_finite_scores(bad_score):
    with pytest.raises(ValueError, match="scores must be finite"):
        build_adaptive_groups(
            native_regions=[10, 11, 12],
            scores=[0.9, bad_score, 0.1],
            fine_regions=1,
            coarse_regions=1,
        )


def test_build_adaptive_groups_rejects_non_integer_native_region_ids():
    with pytest.raises(ValueError, match="native_regions must contain integer IDs"):
        build_adaptive_groups(
            native_regions=[10.5],
            scores=[0.9],
            fine_regions=0,
            coarse_regions=1,
        )


def test_build_region_map_payload_uses_native_region_index_space():
    groups = {0: [10], 1: [12], 2: [11, 13], 3: [14, 15]}

    payload = build_region_map_payload(groups, source_grid_file="grid3_prior_coverage.nc")

    assert payload["n_regions"] == 4
    assert payload["index_space"] == "native_region"
    assert payload["source_grid_file"] == "grid3_prior_coverage.nc"
    assert payload["native_regions"] == [10, 11, 12, 13, 14, 15]
    assert payload["region_map"]["2"] == [11, 13]


def test_build_region_map_payload_rejects_non_integer_group_ids():
    with pytest.raises(ValueError, match="group IDs must be integers"):
        build_region_map_payload({0.5: [10]}, source_grid_file="grid.nc")


def test_build_region_map_payload_rejects_non_integer_member_ids():
    with pytest.raises(ValueError, match="native region members must be integer IDs"):
        build_region_map_payload({0: [10.2]}, source_grid_file="grid.nc")


def test_build_region_map_payload_rejects_duplicate_normalized_group_ids():
    class DuplicateGroupIds:
        def items(self):
            return [(0, [10]), (0.0, [11])]

    with pytest.raises(ValueError, match="duplicate group IDs"):
        build_region_map_payload(DuplicateGroupIds(), source_grid_file="grid.nc")
