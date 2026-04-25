import os
import sys

import numpy as np
import pytest


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fourdenvar.raw_observation_operator import (
    aggregate_observation_covariance,
    apply_raw_observation_operator,
    build_region_shape_operator,
    build_time_aggregation_matrix,
    compare_hx_paths,
)


def test_build_time_aggregation_matrix_averages_three_raw_hours_into_one_window():
    obs_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T01:00:00",
            "2023-08-01T02:00:00",
            "2023-08-01T03:00:00",
            "2023-08-01T04:00:00",
            "2023-08-01T05:00:00",
        ],
        dtype="datetime64[ns]",
    )
    agg_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T03:00:00",
        ],
        dtype="datetime64[ns]",
    )

    aggregation = build_time_aggregation_matrix(obs_hours, agg_hours)

    expected = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ]
    )

    np.testing.assert_allclose(aggregation, expected)


def test_build_time_aggregation_matrix_uses_last_aggregation_spacing_for_final_window():
    obs_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T01:00:00",
            "2023-08-01T02:00:00",
            "2023-08-01T03:00:00",
            "2023-08-01T04:00:00",
            "2023-08-01T05:00:00",
            "2023-08-01T06:00:00",
            "2023-08-01T07:00:00",
        ],
        dtype="datetime64[ns]",
    )
    agg_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T04:00:00",
        ],
        dtype="datetime64[ns]",
    )

    aggregation = build_time_aggregation_matrix(obs_hours, agg_hours)

    expected = np.array(
        [
            [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25],
        ]
    )

    np.testing.assert_allclose(aggregation, expected)


def test_build_time_aggregation_matrix_raises_for_empty_window():
    obs_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T01:00:00",
            "2023-08-01T04:00:00",
            "2023-08-01T05:00:00",
        ],
        dtype="datetime64[ns]",
    )
    agg_hours = np.array(
        [
            "2023-08-01T00:00:00",
            "2023-08-01T02:00:00",
            "2023-08-01T04:00:00",
        ],
        dtype="datetime64[ns]",
    )

    with pytest.raises(ValueError, match="No raw timestamps found"):
        build_time_aggregation_matrix(obs_hours, agg_hours)


def test_build_region_shape_operator_uses_abs_reference_flux_inside_each_region():
    reference_flux = np.array([[-2.0, 1.0, 0.0, 4.0]])
    region_map = {
        "regions": [
            {"region_id": 0, "jacobian_indices": [0, 1]},
            {"region_id": 1, "jacobian_indices": [2, 3]},
        ]
    }

    shape_operator = build_region_shape_operator(reference_flux, region_map)

    expected = np.array(
        [
            [2.0 / 3.0, 0.0],
            [1.0 / 3.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ]
    )

    np.testing.assert_allclose(shape_operator, expected)


def test_build_region_shape_operator_raises_for_empty_region_indices():
    reference_flux = np.array([[-2.0, 1.0, 0.0, 4.0]])
    region_map = {
        "regions": [
            {"region_id": 0, "jacobian_indices": []},
        ]
    }

    with pytest.raises(ValueError, match="empty jacobian_indices"):
        build_region_shape_operator(reference_flux, region_map)


def test_apply_raw_observation_operator_aggregates_after_raw_concentration_calculation():
    x_prior_raw = np.array([10.0, 20.0, 30.0, 40.0])
    z = np.array([3.0, -2.0])
    shape_operator = np.array(
        [
            [0.75, 0.0],
            [0.25, 0.0],
            [0.0, 0.6],
            [0.0, 0.4],
        ]
    )
    raw_observation_operator = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    aggregation = np.array(
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5],
        ]
    )

    result = apply_raw_observation_operator(
        x_prior_raw,
        z,
        shape_operator,
        raw_observation_operator,
        aggregation,
    )

    x_raw = x_prior_raw + shape_operator.dot(z)
    expected = aggregation.dot(raw_observation_operator.dot(x_raw))

    np.testing.assert_allclose(result, expected)


def test_aggregate_observation_covariance_matches_a_r_a_transpose():
    aggregation = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 2.0, -1.0],
        ]
    )
    raw_covariance = np.array(
        [
            [4.0, 1.0, 0.5],
            [1.0, 9.0, -2.0],
            [0.5, -2.0, 16.0],
        ]
    )

    result = aggregate_observation_covariance(aggregation, raw_covariance)

    expected = aggregation.dot(raw_covariance).dot(aggregation.T)

    np.testing.assert_allclose(result, expected)


def test_compare_hx_paths_reports_zero_difference_case():
    compressed_hx = np.array([1.0, 2.0, 3.0])
    raw_hx = np.array([1.0, 2.0, 3.0])

    result = compare_hx_paths(compressed_hx, raw_hx)

    np.testing.assert_allclose(result["difference"], np.zeros(3))
    assert result["max_abs_diff"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)
    assert result["all_close"] is True


def test_compare_hx_paths_raises_for_shape_mismatch():
    compressed_hx = np.array([[1.0, 2.0], [3.0, 4.0]])
    raw_hx = np.array([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(ValueError, match="matching shapes"):
        compare_hx_paths(compressed_hx, raw_hx)
