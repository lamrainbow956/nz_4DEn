"""Regression tests for cycling FourDEnVar overlap stitching."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import xarray as xr


def _install_import_stubs(monkeypatch):
    """Install minimal modules required to import cycling_fourdenvar."""
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    monkeypatch.syspath_prepend(str(src_root))

    fourdenvar_pkg = types.ModuleType("fourdenvar")
    fourdenvar_pkg.__path__ = [str(src_root / "fourdenvar")]
    monkeypatch.setitem(sys.modules, "fourdenvar", fourdenvar_pkg)

    core_pkg = types.ModuleType("fourdenvar.core")
    core_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "fourdenvar.core", core_pkg)

    bias_pkg = types.ModuleType("fourdenvar.bias")
    bias_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "fourdenvar.bias", bias_pkg)

    utils_pkg = types.ModuleType("utils")
    utils_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "utils", utils_pkg)

    def make_module(name):
        module = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    class StateVector:
        def __init__(self, flux, time_coords, grid_coords):
            self.flux = np.asarray(flux)
            self.time_coords = np.asarray(time_coords)
            self.grid_coords = np.asarray(grid_coords)

    state_vector = make_module("fourdenvar.core.state_vector")
    state_vector.StateVector = StateVector

    localization_4d = make_module("fourdenvar.core.localization_4d")
    localization_4d.Localization4DOperator = type("Localization4DOperator", (), {})

    hybrid_covariance = make_module("fourdenvar.core.hybrid_covariance")
    hybrid_covariance.HybridCovariance = type("HybridCovariance", (), {})

    optimizer = make_module("fourdenvar.core.optimizer")
    optimizer.Optimizer4DEnVar = type("Optimizer4DEnVar", (), {})
    optimizer.OptimizeResult = type("OptimizeResult", (), {})

    cost_function = make_module("fourdenvar.core.cost_function")
    cost_function.CostFunction4DEnVar = type("CostFunction4DEnVar", (), {})

    engine = make_module("fourdenvar.engine")
    engine.FourDEnVarEngine = type("FourDEnVarEngine", (), {})
    engine.FourDEnVarResult = type("FourDEnVarResult", (), {})

    scalar_bias = make_module("fourdenvar.bias.scalar_bias")
    scalar_bias.ScalarBiasModel = type("ScalarBiasModel", (), {})

    bias_base = make_module("fourdenvar.bias.base")
    bias_base.BiasModel = type("BiasModel", (), {})

    regional_aggregation = make_module("utils.regional_aggregation")
    regional_aggregation.get_regional_aggregation_config = lambda config: (1, None, None)
    regional_aggregation.aggregate_flux_to_regions = lambda *args, **kwargs: args[0]
    regional_aggregation.expand_regions_to_grid = lambda *args, **kwargs: args[0]
    regional_aggregation.distribute_regions_to_grid_by_prior = lambda *args, **kwargs: args[0]

    construct_jacobian = make_module("construct_jacobian")
    construct_jacobian.construct_jacobian = lambda *args, **kwargs: None
    construct_jacobian.validate_jacobian_dimensions = lambda *args, **kwargs: None
    construct_jacobian.generate_jacobian_if_needed = lambda *args, **kwargs: None

    return importlib.import_module("fourdenvar.cycling_fourdenvar")


def test_overlap_stitches_previous_posterior_and_original_prior(monkeypatch, tmp_path):
    cycling = _install_import_stubs(monkeypatch)

    prior_path = tmp_path / "prior_flux.nc"
    time_ids = np.arange(1, 9)
    prior_flux = np.array([[10 * t + g for g in range(2)] for t in time_ids], dtype=float)
    prior_ds = xr.Dataset(
        data_vars={"NEE": (("time", "grid"), prior_flux)},
        coords={"time": time_ids, "grid": np.arange(2)},
    )
    prior_ds.to_netcdf(prior_path)

    config = {
        "prior_flux": str(prior_path),
        "flux_scale": 1.0,
    }

    previous_posterior = {
        "flux": np.array([[100 * t + g for g in range(2)] for t in time_ids[:6]], dtype=float),
        "time_ids": np.array([1, 2, 3, 4, 5, 6]),
        "time_coords": np.array([101, 102, 103, 104, 105, 106]),
    }

    x_prior = cycling.build_cycle_prior_from_posterior(
        [3, 4, 5, 6, 7, 8],
        config,
        previous_posterior=previous_posterior,
    )

    expected_flux = np.array(
        [
            [300, 301],
            [400, 401],
            [500, 501],
            [600, 601],
            [70, 71],
            [80, 81],
        ],
        dtype=float,
    )
    expected_time_coords = np.array([103, 104, 105, 106, 7, 8])

    np.testing.assert_array_equal(x_prior.flux, expected_flux)
    np.testing.assert_array_equal(x_prior.time_coords, expected_time_coords)
