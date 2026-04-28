import importlib
import os
import sys
import types

import numpy as np
import pytest
import xarray as xr


def _install_construct_jacobian_stubs():
    src_root = os.path.join(os.path.dirname(__file__), "..")
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    util_funcs = types.ModuleType("util_funcs")
    util_funcs.debug = lambda *args, **kwargs: None
    util_funcs.save = lambda *args, **kwargs: None
    util_funcs.grid_sum = lambda *args, **kwargs: None
    util_funcs.groupby_sum_multicoords = lambda da, fields: da
    util_funcs.get_nc_files = lambda *args, **kwargs: []
    util_funcs.stilt2dilution = lambda *args, **kwargs: None
    util_funcs.grid_weight_mean = lambda *args, **kwargs: None
    util_funcs.get_valid_grid_indices = lambda grid: []
    sys.modules["util_funcs"] = util_funcs

    data_pkg = types.ModuleType("data")
    data_pkg.__path__ = []
    sys.modules["data"] = data_pkg

    obs_module = types.ModuleType("data.obs_preprocessor")
    obs_module.ObsPreprocessor = type("ObsPreprocessor", (), {})
    sys.modules["data.obs_preprocessor"] = obs_module

    sys.modules.pop("construct_jacobian", None)
    return importlib.import_module("construct_jacobian")


def test_resolve_jacobian_path_requires_config_entry():
    construct_jacobian = _install_construct_jacobian_stubs()

    with pytest.raises(ValueError, match="jacobian_file"):
        construct_jacobian.resolve_jacobian_path({"input_dir": "input_dir"})


def test_validate_jacobian_semantics_rejects_window_length_mismatch():
    construct_jacobian = _install_construct_jacobian_stubs()
    ds = xr.Dataset(
        coords={
            "obs_time": range(248),
            "station": ["YC", "HXW"],
            "time": range(8),
            "grid": range(67),
        }
    )

    with pytest.raises(ValueError, match="window_length"):
        construct_jacobian.validate_jacobian_semantics(
            ds,
            {
                "stations": ["YC", "HXW"],
                "window_length": 6,
                "obs_hours": [0, 3, 6, 9, 12, 15, 18, 21],
                "use_regional_aggregation": True,
                "n_regions": 67,
            },
            expected_obs_steps=248,
        )


def test_build_hourly_native_response_for_cycle_preserves_hourly_time_axis():
    construct_jacobian = _install_construct_jacobian_stubs()
    dilution = xr.DataArray(
        np.ones((1, 2, 6, 3)),
        dims=("obs_time", "station", "time", "grid"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW", "YC"],
            "time": np.arange(6),
            "grid": np.arange(3),
        },
        name="dilution",
    )

    out = construct_jacobian.build_hourly_native_response_for_cycle(dilution)
    assert out.shape == (1, 2, 6, 3)


def test_build_hourly_native_response_for_cycle_accepts_dataset():
    construct_jacobian = _install_construct_jacobian_stubs()
    dilution = xr.Dataset(
        {
            "dilution": (
                ("obs_time", "station", "time", "grid"),
                np.ones((1, 2, 4, 2)),
            )
        },
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW", "YC"],
            "time": np.arange(4),
            "grid": np.arange(2),
        },
    )

    out = construct_jacobian.build_hourly_native_response_for_cycle(dilution)
    assert out.shape == (1, 2, 4, 2)


def test_build_hourly_native_response_for_cycle_fills_nan_with_zero():
    construct_jacobian = _install_construct_jacobian_stubs()
    dilution = xr.DataArray(
        np.array([[[[1.0, np.nan], [np.nan, 4.0]]]]),
        dims=("obs_time", "station", "time", "grid"),
        coords={
            "obs_time": [np.datetime64("2023-08-01T00:00:00")],
            "station": ["HXW"],
            "time": np.arange(2),
            "grid": np.arange(2),
        },
        name="dilution",
    )

    out = construct_jacobian.build_hourly_native_response_for_cycle(dilution)
    np.testing.assert_allclose(
        out.values,
        np.array([[[[1.0, 0.0], [0.0, 4.0]]]]),
    )
