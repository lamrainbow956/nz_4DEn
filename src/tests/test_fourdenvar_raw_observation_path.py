import importlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

cycling_module = importlib.import_module("fourdenvar.cycling_fourdenvar")
engine_module = importlib.import_module("fourdenvar.engine")
state_vector_module = importlib.import_module("fourdenvar.core.state_vector")
from fourdenvar.late_temporal_aggregation import (
    aggregate_hourly_obs_to_cycle_space,
    build_cycle_observation_aggregation_matrix,
)
from fourdenvar.cycling_fourdenvar import build_late_temporal_cycle_operator
from utils.regional_aggregation import aggregate_flux_to_regions


StateVector = state_vector_module.StateVector


def test_engine_run_uses_passed_effective_operator_for_cost_and_diagnostics(monkeypatch):
    captured = {}

    class FakeCostFunction:
        def __init__(self, H, y, R, B, x_b, **kwargs):
            captured["H"] = np.array(H, copy=True)
            captured["R"] = np.array(R, copy=True)
            self.H = np.array(H, copy=True)

        def __call__(self, x):
            x = np.asarray(x, dtype=float)
            return 0.0, np.zeros_like(x)

    class FakeOptimizer:
        def __init__(self, **kwargs):
            pass

        def minimize(self, fun, grad, x0, bounds=None):
            return SimpleNamespace(
                x=np.array(x0, copy=True),
                success=True,
                message="ok",
                niter=0,
                nfev=1,
                fun=float(fun(x0)),
                grad_norm=float(np.linalg.norm(grad(x0))),
            )

    monkeypatch.setattr(engine_module, "CostFunction4DEnVar", FakeCostFunction)
    monkeypatch.setattr(engine_module, "Optimizer4DEnVar", FakeOptimizer)

    regional_state = np.array([[2.0, -1.0]])
    x_prior = StateVector(
        flux=regional_state,
        time_coords=np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]"),
        grid_coords=np.array([(0.0, 0.0), (1.0, 0.0)], dtype=object),
    )
    effective_h = np.array(
        [
            [2.5, 1.5],
            [-1.0, 4.0],
        ]
    )
    observations = np.array([5.0, -3.0])
    observation_covariance = np.array([[2.0, 0.0], [0.0, 3.0]])

    engine = engine_module.FourDEnVarEngine(
        {
            "observation_operator_source_path": "hourly_native_response",
            "max_iterations": 1,
        }
    )

    result = engine.run(
        x_prior=x_prior,
        H=effective_h,
        y=observations,
        R=observation_covariance,
        B_static=np.ones(2),
        B_flow=np.ones(2),
    )

    np.testing.assert_allclose(captured["H"], effective_h)
    np.testing.assert_allclose(captured["R"], observation_covariance)
    expected_y = effective_h.dot(regional_state.reshape(-1))
    np.testing.assert_allclose(result.y_prior, expected_y)
    np.testing.assert_allclose(result.y_posterior, expected_y)
    np.testing.assert_allclose(result.x_final.flux, regional_state)


def test_cycling_shape_operator_and_expansion_preserve_regional_state(monkeypatch):
    native_flux = np.array(
        [
            [6.0, 2.0, 0.0, 6.0],
            [4.0, 2.0, 2.0, 4.0],
        ]
    )

    def fake_build_cycle_prior_native(cycle_hours, config):
        return StateVector(
            flux=native_flux,
            time_coords=np.array(
                ["2023-08-01T00:00:00", "2023-08-01T03:00:00"],
                dtype="datetime64[ns]",
            ),
            grid_coords=np.array(
                [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)],
                dtype=object,
            ),
        )

    monkeypatch.setattr(cycling_module, "build_cycle_prior_native", fake_build_cycle_prior_native)

    config = {
        "region_map": {
            0: np.array([0, 1], dtype=int),
            1: np.array([2, 3], dtype=int),
        }
    }

    shape_operator = cycling_module.build_region_shape_operator_for_cycle([1, 2], config)

    expected_shape_operator = np.array(
        [
            [0.75, 0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0 / 3.0, 0.0],
            [0.0, 0.0, 1.0 / 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / 3.0],
            [0.0, 0.0, 0.0, 2.0 / 3.0],
        ]
    )
    np.testing.assert_allclose(shape_operator, expected_shape_operator)

    regional_state = np.array(
        [
            [7.0, -3.0],
            [2.0, 6.0],
        ]
    )
    raw_flux = cycling_module.expand_regional_state_to_raw_flux(
        regional_state=regional_state.reshape(-1),
        region_shape_operator=shape_operator,
        aggregation_method="sum",
    ).reshape(native_flux.shape)

    roundtrip = aggregate_flux_to_regions(
        raw_flux,
        config["region_map"],
        n_regions=2,
        aggregation_method="sum",
    )

    np.testing.assert_allclose(roundtrip, regional_state)


def test_build_region_shape_operator_for_cycle_expands_over_state_bins(monkeypatch):
    native_flux = np.array(
        [
            [6.0, 2.0, 0.0, 6.0],
            [4.0, 2.0, 2.0, 4.0],
        ]
    )

    def fake_build_cycle_prior_native(cycle_hours, config):
        return StateVector(
            flux=native_flux,
            time_coords=np.array(
                ["2023-08-01T00:00:00", "2023-08-01T03:00:00"],
                dtype="datetime64[ns]",
            ),
            grid_coords=np.array(
                [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)],
                dtype=object,
            ),
        )

    monkeypatch.setattr(cycling_module, "build_cycle_prior_native", fake_build_cycle_prior_native)

    config = {
        "region_map": {
            0: np.array([0, 1], dtype=int),
            1: np.array([2, 3], dtype=int),
        }
    }

    shape_operator = cycling_module.build_region_shape_operator_for_cycle([1, 2], config)

    expected = np.array(
        [
            [0.75, 0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0 / 3.0, 0.0],
            [0.0, 0.0, 1.0 / 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / 3.0],
            [0.0, 0.0, 0.0, 2.0 / 3.0],
        ]
    )

    np.testing.assert_allclose(shape_operator, expected)


def test_build_cycle_observation_aggregation_matrix_groups_three_hours():
    obs_hours = [1, 2, 3, 4, 5, 6]
    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=obs_hours,
        sub_daily_agg="3h",
        n_stations=2,
        reduction="sum",
    )

    assert matrix.shape == (4, 12)
    expected = np.array(
        [
            [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1],
        ],
        dtype=float,
    )
    np.testing.assert_allclose(matrix, expected)


def test_aggregate_hourly_obs_to_cycle_space_preserves_station_order():
    hourly = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
            [6.0, 60.0],
        ]
    )

    aggregated = aggregate_hourly_obs_to_cycle_space(
        hourly_obs=hourly,
        obs_hours=[1, 2, 3, 4, 5, 6],
        sub_daily_agg="3h",
        reduction="sum",
    )

    np.testing.assert_allclose(
        aggregated,
        np.array(
            [
                [6.0, 60.0],
                [15.0, 150.0],
            ]
        ),
    )


def test_build_cycle_observation_aggregation_matrix_rebases_shifted_hours():
    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=[7, 8, 9],
        sub_daily_agg="3h",
        n_stations=2,
        reduction="sum",
    )

    assert matrix.shape == (2, 6)
    expected = np.array(
        [
            [1, 0, 1, 0, 1, 0],
            [0, 1, 0, 1, 0, 1],
        ],
        dtype=float,
    )
    np.testing.assert_allclose(matrix, expected)


def test_build_cycle_observation_aggregation_matrix_defaults_to_mean():
    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=1,
    )

    np.testing.assert_allclose(matrix, np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]))


def test_build_cycle_observation_aggregation_matrix_rejects_nonpositive_hours():
    with pytest.raises(ValueError, match="obs_hours must be positive integers"):
        build_cycle_observation_aggregation_matrix(
            obs_hours=[0, 1, 2],
            sub_daily_agg="3h",
            n_stations=1,
        )


def test_build_late_temporal_cycle_operator_matches_manual_AHE():
    h_hourly_native = np.array(
        [
            [[1.0, 2.0], [10.0, 20.0]],
            [[3.0, 4.0], [30.0, 40.0]],
            [[5.0, 6.0], [50.0, 60.0]],
        ]
    )
    region_shape = np.eye(2)
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=2,
        reduction="sum",
    )

    result = build_late_temporal_cycle_operator(
        hourly_native_operator=h_hourly_native,
        observation_aggregation=aggregation,
        region_shape_operator=region_shape,
    )

    expected = np.array([[9.0, 12.0], [90.0, 120.0]])
    np.testing.assert_allclose(result, expected)


def test_build_late_temporal_cycle_operator_respects_nontrivial_region_shape():
    h_hourly_native = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )
    region_shape = np.array([[1.0], [2.0]])
    aggregation = build_cycle_observation_aggregation_matrix(
        obs_hours=[1, 2, 3],
        sub_daily_agg="3h",
        n_stations=2,
        reduction="sum",
    )

    result = build_late_temporal_cycle_operator(
        hourly_native_operator=h_hourly_native,
        observation_aggregation=aggregation,
        region_shape_operator=region_shape,
    )

    np.testing.assert_allclose(result, np.array([[3.0], [6.0]]))
