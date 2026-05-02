from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from rank_active_regions import (
    build_active_region_map,
    rank_regions,
    state_regions_to_native_regions,
    update_config_for_active_regions,
)


def test_rank_regions_orders_by_combined_score():
    sensitivity = np.array([10.0, 1.0, 5.0])
    truth_gap = np.array([1.0, 20.0, 3.0])

    ranking = rank_regions(sensitivity, truth_gap)

    assert [item["region"] for item in ranking] == [1, 2, 0]
    assert ranking[0]["combined_score"] == 20.0


def test_build_active_region_map_reindexes_selected_native_regions():
    selected = [5, 2, 9]

    payload = build_active_region_map(selected, source_grid_file="grid.nc")

    assert payload["n_regions"] == 3
    assert payload["index_space"] == "native_region"
    assert payload["native_regions"] == [2, 5, 9]
    assert payload["region_map"] == {"0": [2], "1": [5], "2": [9]}


def test_state_regions_to_native_regions_translates_existing_state_indices():
    region_map = {0: np.array([10]), 1: np.array([18]), 2: np.array([20, 22])}

    native_regions = state_regions_to_native_regions([2, 0], region_map)

    assert native_regions == [10, 20, 22]


def test_update_config_for_active_regions_sets_background_subtraction():
    config = {"name": "base", "grid_file": "grid.nc", "prior_flux_grid_file": "grid.nc"}

    updated = update_config_for_active_regions(
        config,
        tag="active20",
        n_regions=20,
        region_map_file="input_dir/grid/region_map_active20.json",
    )

    assert updated["name"] == "base_active20"
    assert updated["n_regions"] == 20
    assert updated["region_map_file"] == "input_dir/grid/region_map_active20.json"
    assert updated["subtract_inactive_background"] is True
