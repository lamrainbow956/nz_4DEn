import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from build_adaptive_region_map import (  # noqa: E402
    build_adaptive_groups,
    build_landcover_footprint_groups,
    build_from_metric_table,
    build_region_map_payload,
    compute_region_scores,
    load_landcover_profiles_from_grid,
    load_metric_table,
    normalize_metric,
    resolve_effective_weights,
    validate_mode_inputs,
    validate_output_tag,
    write_region_design_outputs,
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


def test_validate_output_tag_accepts_filename_safe_slug():
    assert validate_output_tag("grid3_adaptive-f20.c8") == "grid3_adaptive-f20.c8"


@pytest.mark.parametrize("tag", ["", "   ", ".", "..", "../escape", "..\\escape", "nested/path"])
def test_validate_output_tag_rejects_path_like_or_empty_tags(tag):
    with pytest.raises(ValueError, match="tag"):
        validate_output_tag(tag)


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


def test_build_landcover_footprint_groups_prioritizes_landcover_over_region_id():
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    native_regions = [10, 11, 12, 13, 14, 15]
    landcover_profiles = {
        10: [1.0, 0.0],
        11: [1.0, 0.0],
        12: [0.0, 1.0],
        13: [0.0, 1.0],
        14: [1.0, 0.0],
        15: [0.0, 1.0],
    }

    groups = build_landcover_footprint_groups(
        native_regions=native_regions,
        scores=scores,
        fine_regions=2,
        coarse_regions=2,
        landcover_profiles=landcover_profiles,
        footprint_features={region: [float(region)] for region in native_regions},
        prior_flux={region: float(region) for region in native_regions},
    )

    assert groups[0] == [10]
    assert groups[1] == [12]
    coarse_groups = [set(members) for group_id, members in groups.items() if group_id >= 2]
    assert {11, 14} in coarse_groups
    assert {13, 15} in coarse_groups


def test_load_landcover_profiles_from_grid_uses_area_weighted_one_hot_fractions(tmp_path):
    grid_path = tmp_path / "grid.nc"
    ds = xr.Dataset(
        data_vars={
            "regidx": (("lat", "lon"), np.array([[10, 10], [11, 11]], dtype=float)),
            "land": (("lat", "lon"), np.array([[1, 1], [1, 1]], dtype=int)),
            "area": (("lat", "lon"), np.array([[1.0, 3.0], [2.0, 2.0]], dtype=float)),
            "EBF": (("lat", "lon"), np.array([[1, 0], [0, 0]], dtype=int)),
            "cropland": (("lat", "lon"), np.array([[0, 1], [1, 1]], dtype=int)),
            "water": (("lat", "lon"), np.array([[0, 0], [0, 0]], dtype=int)),
        },
        coords={"lat": [0, 1], "lon": [0, 1]},
    )
    ds.to_netcdf(grid_path)

    profiles = load_landcover_profiles_from_grid(
        grid_path,
        native_regions=[10, 11],
        landcover_vars=["EBF", "cropland", "water"],
    )

    np.testing.assert_allclose(profiles[10], [0.25, 0.75, 0.0])
    np.testing.assert_allclose(profiles[11], [0.0, 1.0, 0.0])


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


def test_write_region_design_outputs_creates_map_scores_groups_and_summary(tmp_path):
    groups = {0: [10], 1: [11, 12]}
    scores = np.array([0.9, 0.2, 0.1])
    metrics = {"sensitivity": np.array([10.0, 2.0, 1.0])}
    effective_weights = {"sensitivity": 1.0}

    created = write_region_design_outputs(
        output_root=tmp_path / "results",
        grid_dir=tmp_path / "input_dir" / "grid",
        tag="unit",
        source_grid_file="grid3_prior_coverage.nc",
        native_regions=[10, 11, 12],
        groups=groups,
        scores=scores,
        metrics=metrics,
        effective_weights=effective_weights,
        mode="assimilation",
    )

    region_map_path = Path(created["region_map"])
    scores_path = Path(created["scores"])
    groups_path = Path(created["groups"])
    summary_path = Path(created["summary"])

    assert region_map_path == tmp_path / "input_dir" / "grid" / "region_map_grid3_adaptive_unit.json"
    assert scores_path == tmp_path / "results" / "region_design" / "unit" / "region_scores.csv"
    assert groups_path == tmp_path / "results" / "region_design" / "unit" / "region_groups.csv"
    assert summary_path == tmp_path / "results" / "region_design" / "unit" / "region_design_summary.json"

    payload = json.loads(region_map_path.read_text(encoding="utf-8"))
    assert payload["region_map"] == {"0": [10], "1": [11, 12]}

    score_lines = scores_path.read_text(encoding="utf-8").splitlines()
    assert score_lines[0] == "native_region,score,sensitivity"
    assert score_lines[1].startswith("10,0.9,10.0")

    group_lines = groups_path.read_text(encoding="utf-8").splitlines()
    assert group_lines[0] == "state_region,native_regions,n_native_regions"
    assert "1,11 12,2" in group_lines

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "assimilation"
    assert summary["n_regions"] == 2


def test_write_region_design_outputs_rejects_length_mismatch(tmp_path):
    with pytest.raises(ValueError, match="native region count .* score count"):
        write_region_design_outputs(
            output_root=tmp_path / "results",
            grid_dir=tmp_path / "grid",
            tag="unit",
            source_grid_file="grid.nc",
            native_regions=[10, 11],
            groups={0: [10], 1: [11]},
            scores=[0.1],
            metrics={"sensitivity": [1.0, 2.0]},
            effective_weights={"sensitivity": 1.0},
            mode="assimilation",
        )


def test_write_region_design_outputs_rejects_groups_missing_native_region(tmp_path):
    with pytest.raises(ValueError, match="missing native region IDs.*12"):
        write_region_design_outputs(
            output_root=tmp_path / "results",
            grid_dir=tmp_path / "grid",
            tag="unit",
            source_grid_file="grid.nc",
            native_regions=[10, 11, 12],
            groups={0: [10], 1: [11]},
            scores=[0.9, 0.2, 0.1],
            metrics={"sensitivity": [10.0, 2.0, 1.0]},
            effective_weights={"sensitivity": 1.0},
            mode="assimilation",
        )

    assert not (tmp_path / "grid" / "region_map_grid3_adaptive_unit.json").exists()
    assert not (tmp_path / "results" / "region_design" / "unit" / "region_scores.csv").exists()


def test_write_region_design_outputs_rejects_groups_with_extra_native_region(tmp_path):
    with pytest.raises(ValueError, match="extra native region IDs.*13"):
        write_region_design_outputs(
            output_root=tmp_path / "results",
            grid_dir=tmp_path / "grid",
            tag="unit",
            source_grid_file="grid.nc",
            native_regions=[10, 11, 12],
            groups={0: [10], 1: [11, 12, 13]},
            scores=[0.9, 0.2, 0.1],
            metrics={"sensitivity": [10.0, 2.0, 1.0]},
            effective_weights={"sensitivity": 1.0},
            mode="assimilation",
        )

    assert not (tmp_path / "grid" / "region_map_grid3_adaptive_unit.json").exists()
    assert not (tmp_path / "results" / "region_design" / "unit" / "region_scores.csv").exists()


def test_build_from_metric_table_writes_outputs_from_config(tmp_path):
    workflow_dir = tmp_path / "workflow"
    output_dir = tmp_path / "results"
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        f"workflow_dir: {workflow_dir}\n"
        f"output_dir: {output_dir}\n"
        "grid_file: grid3_prior_coverage.nc\n",
        encoding="utf-8",
    )
    metric_path = tmp_path / "metrics.csv"
    metric_path.write_text(
        "native_region,sensitivity,prior_flux\n"
        "10,3.0,0.0\n"
        "11,2.0,1.0\n"
        "12,1.0,2.0\n",
        encoding="utf-8",
    )

    created = build_from_metric_table(
        argparse.Namespace(
            config=config_path,
            metrics=metric_path,
            tag="candidate",
            fine_regions=1,
            coarse_regions=1,
            coarse_grouping="round-robin",
            mode="osse-eval",
            true_flux_path="truth.nc",
        )
    )

    assert Path(created["region_map"]) == workflow_dir / "input_dir" / "grid" / "region_map_grid3_adaptive_candidate.json"
    summary = json.loads(Path(created["summary"]).read_text(encoding="utf-8"))
    assert summary["mode"] == "osse-eval"
    assert summary["n_regions"] == 2


def test_build_from_metric_table_can_use_landcover_footprint_grouping(tmp_path):
    workflow_dir = tmp_path / "workflow"
    grid_dir = workflow_dir / "input_dir" / "grid"
    grid_dir.mkdir(parents=True)
    output_dir = tmp_path / "results"
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        f"workflow_dir: {workflow_dir}\n"
        f"output_dir: {output_dir}\n"
        "grid_file: grid.nc\n",
        encoding="utf-8",
    )
    xr.Dataset(
        data_vars={
            "regidx": (("lat", "lon"), np.array([[10, 11, 12, 13, 14, 15]], dtype=float)),
            "land": (("lat", "lon"), np.ones((1, 6), dtype=int)),
            "area": (("lat", "lon"), np.ones((1, 6), dtype=float)),
            "EBF": (("lat", "lon"), np.array([[1, 1, 0, 1, 0, 0]], dtype=int)),
            "cropland": (("lat", "lon"), np.array([[0, 0, 1, 0, 1, 1]], dtype=int)),
        },
        coords={"lat": [0], "lon": np.arange(6)},
    ).to_netcdf(grid_dir / "grid.nc")
    metric_path = tmp_path / "metrics.csv"
    metric_path.write_text(
        "native_region,sensitivity,prior_flux\n"
        "10,9.0,0.0\n"
        "11,1.0,1.0\n"
        "12,8.0,2.0\n"
        "13,2.0,3.0\n"
        "14,3.0,4.0\n"
        "15,4.0,5.0\n",
        encoding="utf-8",
    )

    created = build_from_metric_table(
        argparse.Namespace(
            config=config_path,
            metrics=metric_path,
            tag="landcover",
            fine_regions=2,
            coarse_regions=2,
            coarse_grouping="landcover-footprint",
            mode="assimilation",
            true_flux_path=None,
        )
    )

    groups_path = Path(created["groups"])
    groups_text = groups_path.read_text(encoding="utf-8")
    assert "2,11 13,2" in groups_text
    assert "3,14 15,2" in groups_text
