import importlib
import uuid
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import yaml

from scripts.compare_dilution_compression import (
    compare_hx_arrays,
    load_config,
    prepare_config,
    resolve_cycle_hours,
    summarize_difference,
)


def test_summarize_difference_reports_basic_statistics():
    left = np.array([1.0, 3.0, 5.0])
    right = np.array([1.0, 1.0, 1.0])

    summary = summarize_difference(left, right)

    assert summary["n_values"] == 3
    assert summary["max_abs_diff"] == 4.0
    assert np.isclose(summary["mean_abs_diff"], 2.0)
    assert np.isclose(summary["rmse"], np.sqrt((0.0**2 + 2.0**2 + 4.0**2) / 3.0))


def test_compare_hx_arrays_reports_bias_and_correlation():
    hx_raw = np.array([1.0, 2.0, 3.0, 4.0])
    hx_cmp = np.array([1.5, 1.5, 3.5, 3.5])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert "bias" in summary
    assert "correlation" in summary
    assert np.isclose(summary["bias"], np.mean(hx_raw - hx_cmp))


def test_summarize_difference_rejects_shape_mismatch():
    left = np.array([[1.0], [2.0]])
    right = np.array([1.0, 2.0])

    try:
        summarize_difference(left, right)
    except ValueError as exc:
        assert "matching shapes" in str(exc)
    else:
        raise AssertionError("Expected summarize_difference to reject shape mismatch")


def test_compare_hx_arrays_handles_constant_inputs_without_nan_correlation():
    hx_raw = np.array([1.0, 1.0, 1.0, 1.0])
    hx_cmp = np.array([1.0, 1.0, 1.0, 1.0])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert np.isfinite(summary["correlation"])
    assert summary["correlation"] == 1.0


def test_load_config_reads_yaml():
    path = Path(f"tests/test_scripts/_tmp_compare_dilution_config_{uuid.uuid4().hex}.yml")
    path.write_text(
        yaml.safe_dump({"name": "demo", "window_length": 8, "cycle_interval": 6}),
        encoding="utf-8",
    )
    try:
        config = load_config(path)
    finally:
        path.unlink(missing_ok=True)

    assert config["name"] == "demo"
    assert config["window_length"] == 8


def test_load_config_rejects_non_mapping_yaml():
    payload = yaml.safe_dump(["demo", "not-a-mapping"])

    with patch("builtins.open", mock_open(read_data=payload)):
        try:
            load_config("config.yml")
        except ValueError as exc:
            assert "mapping" in str(exc)
        else:
            raise AssertionError("Expected load_config to reject non-mapping YAML")


def test_resolve_cycle_hours_for_cycle_one():
    config = {"window_length": 8, "cycle_interval": 6}

    cycle_hours = resolve_cycle_hours(config, cycle_idx=1, n_time_steps=248)

    assert cycle_hours == [1, 2, 3, 4, 5, 6, 7, 8]


def test_prepare_config_adds_regional_fields_without_mutating_input(monkeypatch):
    source = {"use_regional_aggregation": True, "window_length": 8}
    cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
    regional_module = importlib.import_module("utils.regional_aggregation")

    def fake_sync(cfg):
        cfg["window_length"] = 9
        return cfg

    def fake_regions(cfg):
        return 2, {"0": [0], "1": [1]}, np.array([1.0, 2.0])

    monkeypatch.setattr(cycling_module, "sync_window_length_with_jacobian", fake_sync)
    monkeypatch.setattr(regional_module, "get_regional_aggregation_config", fake_regions)

    prepared = prepare_config(source)

    assert source == {"use_regional_aggregation": True, "window_length": 8}
    assert prepared["window_length"] == 9
    assert prepared["n_regions"] == 2
    assert prepared["region_map"] == {"0": [0], "1": [1]}
