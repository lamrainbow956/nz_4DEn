import importlib
import os
import sys
import types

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
